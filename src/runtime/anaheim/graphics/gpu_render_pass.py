"""활성 SDL3 GPU 렌더 패스의 바인딩 및 그리기 명령 기록 기능을 제공합니다."""

from __future__ import annotations

from ctypes import byref
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_pass_base import GPUPassBase
from .gpu_types import (
    GPUColor,
    GPUIndexElementSize,
    GPULoadOp,
    GPURect,
    GPUStoreOp,
    GPUViewport,
    _to_sdl_index_element_size,
    _to_sdl_load_op,
    _to_sdl_store_op,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .gpu_buffer import GPUBuffer
    from .gpu_command_buffer import GPUCommandBuffer
    from .gpu_graphics_pipeline import GPUGraphicsPipeline
    from .gpu_mesh import GPUMesh
    from .gpu_sampler import GPUSampler
    from .gpu_target import GPUTarget
    from .gpu_texture import GPUTexture2D


@dataclass(frozen=True, slots=True)
class GPUColorTargetInfo:
    """렌더 패스의 컬러 출력 타깃 동작을 정의합니다."""

    target: GPUTarget
    """렌더링 결과를 출력할 타깃."""

    load_op: GPULoadOp = GPULoadOp.CLEAR
    """패스 시작 시 기존 내용을 처리하는 방식."""

    store_op: GPUStoreOp = GPUStoreOp.STORE
    """패스 종료 시 렌더링 결과를 저장하는 방식."""

    clear_color: GPUColor = GPUColor()
    """load_op이 CLEAR일 때 사용할 초기화 색상."""

    cycle: bool = False
    """기존 리소스가 사용 중일 때 새 내부 버퍼로 순환할지 여부."""


@dataclass(frozen=True, slots=True)
class GPUDepthStencilTargetInfo:
    """렌더 패스의 깊이·스텐실 출력 타깃 동작을 정의합니다."""

    load_op: GPULoadOp = GPULoadOp.CLEAR
    """깊이 버퍼 시작 처리 방식."""

    store_op: GPUStoreOp = GPUStoreOp.DONT_CARE
    """깊이 버퍼 종료 저장 방식."""

    clear_depth: float = 1.0
    """load_op이 CLEAR일 때 사용할 초기 깊이 값."""

    stencil_load_op: GPULoadOp = GPULoadOp.DONT_CARE
    """스텐실 버퍼 시작 처리 방식."""

    stencil_store_op: GPUStoreOp = GPUStoreOp.DONT_CARE
    """스텐실 버퍼 종료 저장 방식."""

    clear_stencil: int = 0
    """stencil_load_op이 CLEAR일 때 사용할 초기 스텐실 값."""

    cycle: bool = False
    """기존 깊이 리소스가 사용 중일 때 새 내부 버퍼로 순환할지 여부."""


class GPURenderPass(GPUPassBase):
    """래스터 파이프라인, 버퍼·샘플러·유니폼 바인딩과 그리기 명령을 기록합니다."""

    def __init__(
        self,
        command_buffer: GPUCommandBuffer,
        handle: SDL.GPURenderPass,
        target: GPUTarget,
    ) -> None:
        """활성 네이티브 렌더 패스 핸들을 감싸 초기화합니다.

        Args:
            command_buffer: 해당 패스가 속한 GPU 명령 버퍼
            handle: SDL3 GPU 렌더 패스 네이티브 핸들
            target: 해당 패스가 출력하는 컬러·깊이 타깃
        """
        super().__init__(command_buffer)
        self._handle: SDL.GPURenderPass | None = handle
        self._target: GPUTarget = target
        self._has_pipeline: bool = False

    @property
    def target(self) -> GPUTarget:
        """해당 렌더 패스가 출력하는 타깃을 반환합니다."""
        return self._target

    def bind_pipeline(self, pipeline: GPUGraphicsPipeline) -> None:
        """이후 그리기에 사용할 그래픽스 파이프라인을 바인딩합니다.

        Args:
            pipeline: 출력 타깃 형식과 호환되는 그래픽스 파이프라인

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 파이프라인이 해제된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        SDL.BindGPUGraphicsPipeline(handle, pipeline._require_open())
        self._has_pipeline = True

    def set_viewport(self, viewport: GPUViewport) -> None:
        """클립 공간을 화면 픽셀 좌표로 매핑할 뷰포트를 설정합니다.

        Args:
            viewport: 적용할 뷰포트 영역과 깊이 범위

        Raises:
            RuntimeError: 패스가 이미 종료된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        native: SDL.GPUViewport = SDL.GPUViewport(
            x=viewport.x,
            y=viewport.y,
            w=viewport.width,
            h=viewport.height,
            min_depth=viewport.min_depth,
            max_depth=viewport.max_depth,
        )
        SDL.SetGPUViewport(handle, byref(native))

    def set_scissor(self, rect: GPURect) -> None:
        """그리기를 허용할 픽셀 시저 영역을 설정합니다.

        Args:
            rect: 렌더링을 제한할 정수 픽셀 사각형

        Raises:
            RuntimeError: 패스가 이미 종료된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        native: SDL.Rect = SDL.Rect(x=rect.x, y=rect.y, w=rect.width, h=rect.height)
        SDL.SetGPUScissor(handle, byref(native))

    def bind_vertex_buffers(self, first_slot: int, bindings: Sequence[tuple[GPUBuffer, int]]) -> None:
        """지정한 슬롯부터 하나 이상의 (버퍼, 오프셋) 쌍을 정점 버퍼로 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 정점 버퍼 슬롯 번호
            bindings: 순서대로 연결할 (정점 버퍼, 바이트 오프셋) 목록

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        if not bindings:
            return

        native_bindings: list[SDL.GPUBufferBinding] = [
            SDL.GPUBufferBinding(buffer=buffer._require_open(), offset=offset) for buffer, offset in bindings
        ]
        native_array: object = (SDL.GPUBufferBinding * len(native_bindings))(*native_bindings)
        SDL.BindGPUVertexBuffers(handle, first_slot, native_array, len(native_bindings))

    def bind_index_buffer(
        self,
        buffer: GPUBuffer,
        element_size: GPUIndexElementSize = GPUIndexElementSize.UINT32,
        *,
        offset: int = 0,
    ) -> None:
        """인덱스 그리기 명령에서 읽을 인덱스 버퍼를 바인딩합니다.

        Args:
            buffer: 인덱스 데이터를 보관하는 GPU 버퍼
            element_size: 인덱스 원소의 비트 크기
            offset: 버퍼 시작 기준 바이트 오프셋

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        binding: SDL.GPUBufferBinding = SDL.GPUBufferBinding(buffer=buffer._require_open(), offset=offset)
        SDL.BindGPUIndexBuffer(handle, byref(binding), _to_sdl_index_element_size(element_size))

    def bind_fragment_samplers(
        self,
        first_slot: int,
        bindings: Sequence[tuple[GPUTexture2D, GPUSampler]],
    ) -> None:
        """지정한 슬롯부터 프래그먼트 셰이더 텍스처·샘플러 쌍을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 프래그먼트 샘플러 슬롯 번호
            bindings: 순서대로 연결할 (2차원 텍스처, 샘플러) 쌍 목록

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        if not bindings:
            return

        native_bindings: list[SDL.GPUTextureSamplerBinding] = [
            SDL.GPUTextureSamplerBinding(texture=texture._require_open(), sampler=sampler._require_open())
            for texture, sampler in bindings
        ]
        native_array: object = (SDL.GPUTextureSamplerBinding * len(native_bindings))(*native_bindings)
        SDL.BindGPUFragmentSamplers(handle, first_slot, native_array, len(native_bindings))

    def bind_vertex_storage_buffers(self, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        """정점 셰이더에 읽기 전용 저장 버퍼 목록을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 저장 버퍼 슬롯 번호
            buffers: 순서대로 연결할 읽기 전용 저장 버퍼 목록

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        if not buffers:
            return

        native_buffers: list[SDL.GPUBuffer] = [buffer._require_open() for buffer in buffers]
        native_array: object = (SDL.GPUBuffer * len(native_buffers))(*native_buffers)
        SDL.BindGPUVertexStorageBuffers(handle, first_slot, native_array, len(native_buffers))

    def bind_fragment_storage_buffers(self, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        """프래그먼트 셰이더에 읽기 전용 저장 버퍼 목록을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 저장 버퍼 슬롯 번호
            buffers: 순서대로 연결할 읽기 전용 저장 버퍼 목록

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        handle: SDL.GPURenderPass = self._require_open()
        if not buffers:
            return

        native_buffers: list[SDL.GPUBuffer] = [buffer._require_open() for buffer in buffers]
        native_array: object = (SDL.GPUBuffer * len(native_buffers))(*native_buffers)
        SDL.BindGPUFragmentStorageBuffers(handle, first_slot, native_array, len(native_buffers))

    def push_vertex_uniform_data(self, slot: int, data: bytes) -> None:
        """현재 명령 버퍼의 정점 셰이더 유니폼 슬롯에 바이트 데이터를 전달합니다.

        Args:
            slot: 정점 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 데이터가 비어 있는 경우
            RuntimeError: 패스 또는 명령 버퍼가 이미 종료된 경우
        """
        self._require_open()
        self._command_buffer.push_vertex_uniform_data(slot, data)

    def push_fragment_uniform_data(self, slot: int, data: bytes) -> None:
        """현재 명령 버퍼의 프래그먼트 셰이더 유니폼 슬롯에 바이트 데이터를 전달합니다.

        Args:
            slot: 프래그먼트 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 데이터가 비어 있는 경우
            RuntimeError: 패스 또는 명령 버퍼가 이미 종료된 경우
        """
        self._require_open()
        self._command_buffer.push_fragment_uniform_data(slot, data)

    def draw(
        self,
        vertex_count: int,
        *,
        instance_count: int = 1,
        first_vertex: int = 0,
        first_instance: int = 0,
    ) -> None:
        """바인딩된 파이프라인으로 지정한 정점 범위를 그립니다.

        Args:
            vertex_count: 인스턴스당 그릴 정점 수
            instance_count: 그릴 인스턴스 수
            first_vertex: 정점 버퍼에서 읽기를 시작할 위치
            first_instance: 첫 번째 인스턴스 번호

        Raises:
            RuntimeError: 패스가 종료되었거나 파이프라인이 바인딩되지 않은 경우
        """
        handle: SDL.GPURenderPass = self._require_draw()
        SDL.DrawGPUPrimitives(handle, vertex_count, instance_count, first_vertex, first_instance)

    def draw_indexed(
        self,
        index_count: int,
        *,
        instance_count: int = 1,
        first_index: int = 0,
        vertex_offset: int = 0,
        first_instance: int = 0,
    ) -> None:
        """바인딩된 인덱스 버퍼의 지정 범위를 그립니다.

        Args:
            index_count: 인스턴스당 그릴 인덱스 수
            instance_count: 그릴 인스턴스 수
            first_index: 인덱스 버퍼에서 읽기를 시작할 위치
            vertex_offset: 각 인덱스에 더할 정점 오프셋
            first_instance: 첫 번째 인스턴스 번호

        Raises:
            RuntimeError: 패스가 종료되었거나 파이프라인이 바인딩되지 않은 경우
        """
        handle: SDL.GPURenderPass = self._require_draw()
        SDL.DrawGPUIndexedPrimitives(handle, index_count, instance_count, first_index, vertex_offset, first_instance)

    def draw_mesh(self, mesh: GPUMesh, *, instance_count: int = 1) -> None:
        """메시의 정점·인덱스 버퍼를 바인딩하고 전체 인덱스를 그립니다.

        Args:
            mesh: 그릴 정점·인덱스 버퍼를 보유한 GPU 메시
            instance_count: 그릴 인스턴스 수

        Raises:
            RuntimeError: 패스가 종료되었거나 파이프라인이 바인딩되지 않은 경우
        """
        self._require_draw()
        self.bind_vertex_buffers(0, ((mesh.vertex_buffer, 0),))
        self.bind_index_buffer(mesh.index_buffer, mesh.index_element_size)
        self.draw_indexed(mesh.index_count, instance_count=instance_count)

    @override
    def _end(self) -> None:
        handle: SDL.GPURenderPass = self._require_open()
        self._handle = None
        self._is_ended = True
        SDL.EndGPURenderPass(handle)

    def _require_open(self) -> SDL.GPURenderPass:
        self._validate_recording()
        if self._handle is None:
            raise RuntimeError("렌더 패스가 이미 종료되었습니다.")

        return self._handle

    def _require_draw(self) -> SDL.GPURenderPass:
        handle: SDL.GPURenderPass = self._require_open()
        if not self._has_pipeline:
            raise RuntimeError("그리기 명령 전에 그래픽스 파이프라인을 바인딩해야 합니다.")

        return handle


def _build_sdl_color_target(info: GPUColorTargetInfo) -> SDL.GPUColorTargetInfo:
    return SDL.GPUColorTargetInfo(
        texture=info.target._native_color,
        clear_color=SDL.FColor(info.clear_color.r, info.clear_color.g, info.clear_color.b, info.clear_color.a),
        load_op=_to_sdl_load_op(info.load_op),
        store_op=_to_sdl_store_op(info.store_op),
        cycle=info.cycle,
    )


def _build_sdl_depth_target(
    target: GPUTarget,
    info: GPUDepthStencilTargetInfo,
) -> SDL.GPUDepthStencilTargetInfo | None:
    native_depth: SDL.GPUTexture | None = target._native_depth
    if native_depth is None:
        return None

    return SDL.GPUDepthStencilTargetInfo(
        texture=native_depth,
        clear_depth=info.clear_depth,
        load_op=_to_sdl_load_op(info.load_op),
        store_op=_to_sdl_store_op(info.store_op),
        stencil_load_op=_to_sdl_load_op(info.stencil_load_op),
        stencil_store_op=_to_sdl_store_op(info.stencil_store_op),
        cycle=info.cycle,
        clear_stencil=info.clear_stencil,
    )
