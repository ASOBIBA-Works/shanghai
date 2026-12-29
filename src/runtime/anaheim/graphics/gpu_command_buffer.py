"""GPU 명령 버퍼의 패스 기록, 유니폼 전달 및 제출 기능을 제공합니다."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import wgpu

from .gpu_binding_state import GPUBindingPool, GPUBindingState, GPUUniformStream
from .gpu_compute_pass import GPUComputePass
from .gpu_copy_pass import GPUCopyPass
from .gpu_fence import GPUFence
from .gpu_render_pass import GPUColorTargetOptions, GPUDepthStencilTargetOptions, GPURenderPass
from .gpu_shader_binding import COMPUTE_READ_WRITE_GROUP

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from ..platform import Display
    from .gpu_buffer import GPUBuffer
    from .gpu_pass_base import GPUPassBase
    from .gpu_render_pass import GPUColor


class GPUCommandBuffer:
    """하나의 GPU 명령 버퍼에 패스를 순차 기록하고 제출합니다."""

    def __init__(self, encoder: wgpu.GPUCommandEncoder, queue: wgpu.GPUQueue, binding_pool: GPUBindingPool) -> None:
        """명령을 기록할 인코더와 제출 대상 큐로 초기화합니다.

        Args:
            encoder: 명령을 기록할 wgpu 명령 인코더
            queue: 기록한 명령을 제출할 wgpu 큐
            binding_pool: 바인딩 레이아웃과 유니폼 메모리를 공유하는 풀
        """
        self._encoder: wgpu.GPUCommandEncoder | None = encoder
        self._queue: wgpu.GPUQueue = queue
        self._uniforms: GPUUniformStream = GPUUniformStream(binding_pool)
        # 서로 다른 네이티브 패스 핸들 타입을 단일 활성 슬롯으로 추적합니다.
        self._active_pass: GPUPassBase[Any] | None = None
        self._display: Display | None = None

    @property
    def is_valid(self) -> bool:
        """명령 버퍼가 아직 제출되거나 취소되지 않았는지 반환합니다."""
        return self._encoder is not None

    @property
    def has_active_pass(self) -> bool:
        """현재 진행 중인 패스가 있는지 반환합니다."""
        return self._active_pass is not None

    @property
    def display(self) -> Display | None:
        """진행 중인 렌더 패스가 출력하는 창을 반환하며, 창에 출력하는 패스가 없으면 None입니다."""
        return self._display

    @property
    def active_render_pass(self) -> GPURenderPass | None:
        """진행 중인 렌더 패스를 반환하며, 없으면 None입니다."""
        return self._active_pass if isinstance(self._active_pass, GPURenderPass) else None

    @property
    def active_compute_pass(self) -> GPUComputePass | None:
        """진행 중인 컴퓨트 패스를 반환하며, 없으면 None입니다."""
        return self._active_pass if isinstance(self._active_pass, GPUComputePass) else None

    @property
    def active_copy_pass(self) -> GPUCopyPass | None:
        """진행 중인 복사 패스를 반환하며, 없으면 None입니다."""
        return self._active_pass if isinstance(self._active_pass, GPUCopyPass) else None

    @contextmanager
    def render_pass(
        self,
        color_target: GPUColorTargetOptions,
        depth_target: GPUDepthStencilTargetOptions | None = None,
        *,
        display: Display | None = None,
    ) -> Generator[GPURenderPass, None, None]:
        """with 블록 동안 유효한 렌더 패스를 열고 종료 시 자동으로 닫습니다.

        Args:
            color_target: 컬러 출력 타깃과 초기화·저장 설정
            depth_target: 깊이·스텐실 출력 설정, 미지정 시 깊이 타깃 미사용
            display: 컬러 타깃을 표시할 창, 창에 출력하지 않으면 None

        Yields:
            명령을 기록할 활성 렌더 패스

        Raises:
            ValueError: 컬러·깊이 타깃의 크기가 다르거나 깊이 형식이 올바르지 않은 경우
            RuntimeError: 다른 패스가 진행 중이거나 이미 제출되었거나 시작에 실패한 경우
        """
        gpu_pass: GPURenderPass = self._begin_render_pass(color_target, depth_target)
        self._display = display
        try:
            yield gpu_pass
        finally:
            self._end_pass(gpu_pass)

    @contextmanager
    def compute_pass(
        self,
        storage_buffers: Sequence[GPUBuffer] = (),
    ) -> Generator[GPUComputePass, None, None]:
        """with 블록 동안 유효한 컴퓨트 패스를 열고 종료 시 자동으로 닫습니다.

        Args:
            storage_buffers: 컴퓨트 셰이더에서 읽고 쓸 저장 버퍼 목록, 순서가 슬롯 번호

        Yields:
            명령을 기록할 활성 컴퓨트 패스

        Raises:
            RuntimeError: 다른 패스가 진행 중이거나 이미 제출되었거나 시작에 실패한 경우
        """
        gpu_pass: GPUComputePass = self._begin_compute_pass(storage_buffers)
        try:
            yield gpu_pass
        finally:
            self._end_pass(gpu_pass)

    @contextmanager
    def copy_pass(self) -> Generator[GPUCopyPass, None, None]:
        """with 블록 동안 유효한 복사 패스를 열고 종료 시 자동으로 닫습니다.

        Yields:
            명령을 기록할 활성 복사 패스

        Raises:
            RuntimeError: 다른 패스가 진행 중이거나 이미 제출된 경우
        """
        gpu_pass: GPUCopyPass = self._begin_copy_pass()
        try:
            yield gpu_pass
        finally:
            self._end_pass(gpu_pass)

    def submit(self) -> None:
        """기록한 명령 버퍼를 GPU 장치 큐에 제출합니다.

        Raises:
            RuntimeError: 활성 패스가 남아 있거나 이미 종료되었거나 제출에 실패한 경우

        Note:
            제출 후에는 해당 명령 버퍼에 추가 명령을 기록할 수 없습니다.
        """
        encoder: wgpu.GPUCommandEncoder = self._require_idle()
        self._encoder = None
        try:
            commands: wgpu.GPUCommandBuffer = encoder.finish()
            self._uniforms.flush(self._queue)
            self._queue.submit([commands])
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 명령 버퍼 제출에 실패했습니다. {error}") from error
        finally:
            self._uniforms.release()

    def submit_and_acquire_fence(self) -> GPUFence:
        """명령 버퍼를 제출하고 실행 완료를 추적할 펜스를 반환합니다.

        Returns:
            제출된 작업의 완료 여부를 조회·대기할 GPU 펜스

        Raises:
            RuntimeError: 활성 패스가 남아 있거나 이미 종료되었거나 제출에 실패한 경우

        Note:
            반환된 펜스는 사용이 끝난 뒤 release()로 해제해야 합니다.
        """
        self.submit()
        return GPUFence(self._queue.on_submitted_work_done_async())

    def cancel(self) -> None:
        """기록한 명령을 제출하지 않고 버립니다.

        Raises:
            RuntimeError: 활성 패스가 남아 있거나 이미 종료된 경우
        """
        self._require_idle()
        self._encoder = None
        self._uniforms.release()

    def _begin_render_pass(
        self,
        color_target: GPUColorTargetOptions,
        depth_target: GPUDepthStencilTargetOptions | None = None,
    ) -> GPURenderPass:
        encoder: wgpu.GPUCommandEncoder = self._require_idle()
        native_color: wgpu.RenderPassColorAttachment = self._build_color_target(color_target)
        native_depth: wgpu.RenderPassDepthStencilAttachment | None = None
        if depth_target is not None:
            if color_target.target.size != depth_target.target.size:
                raise ValueError("컬러 타깃과 깊이 타깃의 픽셀 크기가 일치해야 합니다.")

            if not depth_target.target.texture_format.is_depth_format:
                raise ValueError("깊이·스텐실 타깃에는 깊이 픽셀 형식만 지정할 수 있습니다.")

            native_depth = self._build_depth_target(depth_target)

        try:
            handle: wgpu.GPURenderPassEncoder = encoder.begin_render_pass(
                color_attachments=[native_color],
                depth_stencil_attachment=native_depth,
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 렌더 패스 시작에 실패했습니다. {error}") from error

        render_pass: GPURenderPass = GPURenderPass(
            handle,
            GPUBindingState(self._uniforms),
            color_target.target,
            None if depth_target is None else depth_target.target,
        )
        self._active_pass = render_pass
        return render_pass

    def _begin_compute_pass(self, storage_buffers: Sequence[GPUBuffer] = ()) -> GPUComputePass:
        encoder: wgpu.GPUCommandEncoder = self._require_idle()
        bindings: GPUBindingState = GPUBindingState(self._uniforms)
        for slot, buffer in enumerate(storage_buffers):
            bindings.set_resource(COMPUTE_READ_WRITE_GROUP, slot, buffer._native_buffer)

        try:
            handle: wgpu.GPUComputePassEncoder = encoder.begin_compute_pass()
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 컴퓨트 패스 시작에 실패했습니다. {error}") from error

        compute_pass: GPUComputePass = GPUComputePass(handle, bindings)
        self._active_pass = compute_pass
        return compute_pass

    def _begin_copy_pass(self) -> GPUCopyPass:
        copy_pass: GPUCopyPass = GPUCopyPass(self._require_idle())
        self._active_pass = copy_pass
        return copy_pass

    def _end_pass(self, gpu_pass: GPUPassBase[Any]) -> None:
        assert self._active_pass is gpu_pass, "현재 명령 버퍼에서 진행 중인 패스만 종료할 수 있습니다."

        try:
            gpu_pass._end()
        finally:
            self._active_pass = None
            self._display = None

    @property
    def _native_encoder(self) -> wgpu.GPUCommandEncoder:
        if self._encoder is None:
            raise RuntimeError("GPU 명령 버퍼가 이미 제출되거나 취소되었습니다.")

        return self._encoder

    def _require_idle(self) -> wgpu.GPUCommandEncoder:
        encoder: wgpu.GPUCommandEncoder = self._native_encoder
        if self._active_pass is not None:
            raise RuntimeError("진행 중인 GPU 패스를 먼저 종료해야 합니다.")

        return encoder

    @staticmethod
    def _build_color_target(options: GPUColorTargetOptions) -> wgpu.RenderPassColorAttachment:
        color: GPUColor = options.clear_color
        return wgpu.RenderPassColorAttachment(
            view=options.target._native_view,
            load_op=options.load_op._to_wgpu(),
            store_op=options.store_op._to_wgpu(),
            clear_value=(color.r, color.g, color.b, color.a),
        )

    @staticmethod
    def _build_depth_target(options: GPUDepthStencilTargetOptions) -> wgpu.RenderPassDepthStencilAttachment:
        attachment: wgpu.RenderPassDepthStencilAttachment = wgpu.RenderPassDepthStencilAttachment(
            view=options.target._native_view,
            depth_load_op=options.load_op._to_wgpu(),
            depth_store_op=options.store_op._to_wgpu(),
            depth_clear_value=options.clear_depth,
        )
        # wgpu는 스텐실이 없는 형식에 스텐실 동작을 지정하는 것을 허용하지 않습니다.
        if options.target.texture_format.has_stencil:
            attachment.stencil_load_op = options.stencil_load_op._to_wgpu()
            attachment.stencil_store_op = options.stencil_store_op._to_wgpu()
            attachment.stencil_clear_value = options.clear_stencil

        return attachment
