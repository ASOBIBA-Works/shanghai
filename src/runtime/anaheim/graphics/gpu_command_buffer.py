"""SDL3 GPU 명령 버퍼의 패스 기록, 유니폼 전달 및 제출 기능을 제공합니다."""

from __future__ import annotations

from ctypes import byref
from typing import TYPE_CHECKING

from .._dependencies import SDL
from ..platform.display import _check_sdl_result, _get_sdl_error
from .gpu_compute_pass import GPUComputePass, GPUStorageBufferReadWriteBinding
from .gpu_copy_pass import GPUCopyPass
from .gpu_fence import GPUFence
from .gpu_render_pass import (
    GPUColorTargetInfo,
    GPUDepthStencilTargetInfo,
    GPURenderPass,
    _build_sdl_color_target,
    _build_sdl_depth_target,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .gpu_device import GPUDevice
    from .gpu_pass_base import GPUPassBase


class GPUCommandBuffer:
    """하나의 SDL3 GPU 명령 버퍼에 패스를 순차 기록하고 제출합니다."""

    def __init__(self, device: GPUDevice, handle: SDL.GPUCommandBuffer) -> None:
        """획득한 네이티브 명령 버퍼 핸들을 감싸 초기화합니다.

        Args:
            device: 해당 명령 버퍼를 생성한 GPU 장치
            handle: SDL3 GPU 명령 버퍼 네이티브 핸들
        """
        self._device: GPUDevice = device
        self._handle: SDL.GPUCommandBuffer | None = handle
        self._active_pass: GPUPassBase | None = None

    @property
    def is_valid(self) -> bool:
        """명령 버퍼가 아직 제출되거나 취소되지 않았는지 반환합니다."""
        return self._handle is not None

    @property
    def has_active_pass(self) -> bool:
        """현재 진행 중인 패스가 있는지 반환합니다."""
        return self._active_pass is not None

    def begin_render_pass(
        self,
        color_target: GPUColorTargetInfo,
        depth_target: GPUDepthStencilTargetInfo | None = None,
    ) -> GPURenderPass:
        """지정한 컬러·깊이 타깃으로 렌더 패스를 시작합니다.

        Args:
            color_target: 컬러 출력 타깃과 초기화·저장 설정
            depth_target: 깊이·스텐실 출력 설정, 미지정 시 깊이 타깃 미사용

        Returns:
            명령을 기록할 활성 렌더 패스

        Raises:
            RuntimeError: 다른 패스가 진행 중이거나 이미 제출되었거나 시작에 실패한 경우

        Note:
            기록이 끝나면 반드시 end_pass()로 종료해야 합니다.
        """
        command: SDL.GPUCommandBuffer = self._require_idle()
        native_color: SDL.GPUColorTargetInfo = _build_sdl_color_target(color_target)
        native_depth: SDL.GPUDepthStencilTargetInfo | None = (
            _build_sdl_depth_target(color_target.target, depth_target) if depth_target is not None else None
        )
        handle: SDL.GPURenderPass | None = SDL.BeginGPURenderPass(
            command,
            byref(native_color),
            1,
            byref(native_depth) if native_depth is not None else None,
        )
        if not handle:
            raise RuntimeError(f"GPU 렌더 패스 시작에 실패했습니다. {_get_sdl_error()}")

        render_pass: GPURenderPass = GPURenderPass(self, handle, color_target.target)
        self._active_pass = render_pass
        return render_pass

    def begin_compute_pass(
        self,
        storage_buffers: Sequence[GPUStorageBufferReadWriteBinding] = (),
    ) -> GPUComputePass:
        """지정한 읽기·쓰기 저장 버퍼 바인딩으로 컴퓨트 패스를 시작합니다.

        Args:
            storage_buffers: 컴퓨트 셰이더에서 읽고 쓸 저장 버퍼 바인딩 목록

        Returns:
            명령을 기록할 활성 컴퓨트 패스

        Raises:
            RuntimeError: 다른 패스가 진행 중이거나 이미 제출되었거나 시작에 실패한 경우

        Note:
            기록이 끝나면 반드시 end_pass()로 종료해야 합니다.
        """
        command: SDL.GPUCommandBuffer = self._require_idle()
        native_bindings: list[SDL.GPUStorageBufferReadWriteBinding] = [
            SDL.GPUStorageBufferReadWriteBinding(buffer=binding.buffer._require_open(), cycle=binding.cycle)
            for binding in storage_buffers
        ]
        native_array: object = (
            (SDL.GPUStorageBufferReadWriteBinding * len(native_bindings))(*native_bindings) if native_bindings else None
        )
        handle: SDL.GPUComputePass | None = SDL.BeginGPUComputePass(
            command, None, 0, native_array, len(native_bindings)
        )
        if not handle:
            raise RuntimeError(f"GPU 컴퓨트 패스 시작에 실패했습니다. {_get_sdl_error()}")

        compute_pass: GPUComputePass = GPUComputePass(self, handle)
        self._active_pass = compute_pass
        return compute_pass

    def begin_copy_pass(self) -> GPUCopyPass:
        """전송·복사 명령을 기록할 복사 패스를 시작합니다.

        Returns:
            명령을 기록할 활성 복사 패스

        Raises:
            RuntimeError: 다른 패스가 진행 중이거나 이미 제출되었거나 시작에 실패한 경우

        Note:
            기록이 끝나면 반드시 end_pass()로 종료해야 합니다.
        """
        command: SDL.GPUCommandBuffer = self._require_idle()
        handle: SDL.GPUCopyPass | None = SDL.BeginGPUCopyPass(command)
        if not handle:
            raise RuntimeError(f"GPU 복사 패스 시작에 실패했습니다. {_get_sdl_error()}")

        copy_pass: GPUCopyPass = GPUCopyPass(self, handle)
        self._active_pass = copy_pass
        return copy_pass

    def end_pass(self, gpu_pass: GPUPassBase) -> None:
        """이 명령 버퍼에서 시작한 활성 패스를 종료합니다.

        Args:
            gpu_pass: 종료할 활성 GPU 패스

        Raises:
            RuntimeError: 해당 명령 버퍼의 현재 활성 패스가 아닌 경우
        """
        if self._active_pass is not gpu_pass:
            raise RuntimeError("현재 명령 버퍼에서 진행 중인 패스만 종료할 수 있습니다.")

        try:
            gpu_pass._end()
        finally:
            self._active_pass = None

    def push_vertex_uniform_data(self, slot: int, data: bytes) -> None:
        """정점 셰이더 유니폼 버퍼 슬롯에 직렬화한 바이트 데이터를 전달합니다.

        Args:
            slot: 정점 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 데이터가 비어 있는 경우
            RuntimeError: 명령 버퍼가 이미 제출되거나 취소된 경우
        """
        command: SDL.GPUCommandBuffer = self._require_open()
        if not data:
            raise ValueError("유니폼 데이터가 비어 있습니다.")

        SDL.PushGPUVertexUniformData(command, slot, data, len(data))

    def push_fragment_uniform_data(self, slot: int, data: bytes) -> None:
        """프래그먼트 셰이더 유니폼 버퍼 슬롯에 직렬화한 바이트 데이터를 전달합니다.

        Args:
            slot: 프래그먼트 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 데이터가 비어 있는 경우
            RuntimeError: 명령 버퍼가 이미 제출되거나 취소된 경우
        """
        command: SDL.GPUCommandBuffer = self._require_open()
        if not data:
            raise ValueError("유니폼 데이터가 비어 있습니다.")

        SDL.PushGPUFragmentUniformData(command, slot, data, len(data))

    def push_compute_uniform_data(self, slot: int, data: bytes) -> None:
        """컴퓨트 셰이더 유니폼 버퍼 슬롯에 직렬화한 바이트 데이터를 전달합니다.

        Args:
            slot: 컴퓨트 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 데이터가 비어 있는 경우
            RuntimeError: 명령 버퍼가 이미 제출되거나 취소된 경우
        """
        command: SDL.GPUCommandBuffer = self._require_open()
        if not data:
            raise ValueError("유니폼 데이터가 비어 있습니다.")

        SDL.PushGPUComputeUniformData(command, slot, data, len(data))

    def submit(self) -> None:
        """기록한 명령 버퍼를 GPU 장치 큐에 제출합니다.

        Raises:
            RuntimeError: 활성 패스가 남아 있거나 이미 종료되었거나 제출에 실패한 경우

        Note:
            제출 후에는 해당 명령 버퍼에 추가 명령을 기록할 수 없습니다.
        """
        command: SDL.GPUCommandBuffer = self._require_idle()
        self._handle = None
        _check_sdl_result(SDL.SubmitGPUCommandBuffer(command), "GPU 명령 버퍼 제출")

    def submit_and_acquire_fence(self) -> GPUFence:
        """명령 버퍼를 제출하고 실행 완료를 추적할 펜스를 반환합니다.

        Returns:
            제출된 작업의 완료 여부를 조회·대기할 GPU 펜스

        Raises:
            RuntimeError: 활성 패스가 남아 있거나 이미 종료되었거나 펜스 획득에 실패한 경우

        Note:
            반환된 펜스는 사용이 끝난 뒤 close()로 해제해야 합니다.
        """
        command: SDL.GPUCommandBuffer = self._require_idle()
        self._handle = None
        handle: SDL.GPUFence | None = SDL.SubmitGPUCommandBufferAndAcquireFence(command)
        if not handle:
            raise RuntimeError(f"GPU 제출 펜스 획득에 실패했습니다. {_get_sdl_error()}")

        return GPUFence(self._device, handle)

    def cancel(self) -> None:
        """스왑 체인을 획득하지 않은 명령 버퍼의 기록을 취소합니다.

        Raises:
            RuntimeError: 활성 패스가 남아 있거나 이미 종료되었거나 취소에 실패한 경우

        Note:
            스왑 체인 텍스처를 획득한 명령 버퍼는 취소하지 말고 제출해야 합니다.
        """
        command: SDL.GPUCommandBuffer = self._require_idle()
        self._handle = None
        _check_sdl_result(SDL.CancelGPUCommandBuffer(command), "GPU 명령 버퍼 취소")

    def _require_open(self) -> SDL.GPUCommandBuffer:
        if self._handle is None:
            raise RuntimeError("GPU 명령 버퍼가 이미 제출되거나 취소되었습니다.")

        return self._handle

    def _require_idle(self) -> SDL.GPUCommandBuffer:
        command: SDL.GPUCommandBuffer = self._require_open()
        if self._active_pass is not None:
            raise RuntimeError("진행 중인 GPU 패스를 먼저 종료해야 합니다.")

        return command
