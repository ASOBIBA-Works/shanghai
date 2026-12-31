"""렌더, 컴퓨트, 복사 패스와 패스 옵션·전송 위치를 제공합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, ClassVar, override

import wgpu

from ._base import GPUPassBase
from ._buffers import _COPY_ALIGNMENT, GPUIndexElementSize, GPUTransferBufferUsage, _align_copy_size
from ._shader_binding import (
    COMPUTE_RESOURCE_GROUP,
    COMPUTE_UNIFORM_GROUP,
    FRAGMENT_RESOURCE_GROUP,
    FRAGMENT_UNIFORM_GROUP,
    MAX_SAMPLER_SLOTS,
    STORAGE_BINDING_OFFSET,
    VERTEX_RESOURCE_GROUP,
    VERTEX_UNIFORM_GROUP,
)
from ._textures import GPUTextureType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._binding import GPUBindingState
    from ._buffers import GPUBuffer, GPUTransferBuffer
    from ._pipelines import GPUComputePipeline, GPUGraphicsPipeline
    from ._textures import GPUSampler, GPUTarget, GPUTexture


class GPULoadOp(Enum):
    """렌더 패스 시작 시 타깃 내용을 처리하는 방식을 정의합니다."""

    LOAD = auto()
    """기존 타깃 내용을 유지함을 의미합니다."""

    CLEAR = auto()
    """지정한 초기값으로 타깃을 채움을 의미합니다."""

    DONT_CARE = auto()
    """기존 타깃 내용을 보존하지 않음을 의미합니다."""

    def _to_wgpu(self) -> str:
        # wgpu에는 DONT_CARE가 없으므로 기존 내용을 읽어 오지 않는 clear로 대응합니다.
        match self:
            case GPULoadOp.LOAD:
                return "load"
            case GPULoadOp.CLEAR | GPULoadOp.DONT_CARE:
                return "clear"


class GPUStoreOp(Enum):
    """렌더 패스 종료 시 타깃 내용을 저장하는 방식을 정의합니다."""

    STORE = auto()
    """렌더링 결과를 메모리에 저장함을 의미합니다."""

    DONT_CARE = auto()
    """렌더링 결과를 저장하지 않음을 의미합니다."""

    RESOLVE = auto()
    """멀티샘플 결과를 해소 타깃에 기록함을 의미합니다."""

    RESOLVE_AND_STORE = auto()
    """멀티샘플 결과를 해소하고 원본도 저장함을 의미합니다."""

    def _to_wgpu(self) -> str:
        # wgpu의 멀티샘플 해소는 저장 방식이 아니라 별도 해소 타깃으로 지정하므로 RESOLVE 계열은 대응 값이 없습니다.
        match self:
            case GPUStoreOp.STORE:
                return "store"
            case GPUStoreOp.DONT_CARE:
                return "discard"
            case _:
                raise ValueError(f"wgpu에서 지원하지 않는 열거형 값입니다: {self}")


@dataclass(frozen=True, slots=True)
class GPUViewport:
    """클립 공간을 화면 픽셀 좌표로 매핑하는 뷰포트를 정의합니다."""

    x: float
    """뷰포트 왼쪽 X 좌표."""

    y: float
    """뷰포트 위쪽 Y 좌표."""

    width: float
    """뷰포트 너비."""

    height: float
    """뷰포트 높이."""

    min_depth: float = 0.0
    """최소 깊이 값."""

    max_depth: float = 1.0
    """최대 깊이 값."""


@dataclass(frozen=True, slots=True)
class GPURect:
    """시저 영역 등에 사용하는 정수 픽셀 사각형을 정의합니다."""

    x: int
    """사각형 왼쪽 X 좌표."""

    y: int
    """사각형 위쪽 Y 좌표."""

    width: int
    """사각형 너비."""

    height: int
    """사각형 높이."""


@dataclass(frozen=True, slots=True)
class GPUColorTargetOptions:
    """렌더 패스의 컬러 출력 타깃 동작을 정의합니다."""

    target: GPUTarget
    """렌더링 결과를 출력할 타깃."""

    load_op: GPULoadOp = GPULoadOp.CLEAR
    """패스 시작 시 기존 내용을 처리하는 방식."""

    store_op: GPUStoreOp = GPUStoreOp.STORE
    """패스 종료 시 렌더링 결과를 저장하는 방식."""

    clear_color: tuple[int, int, int, int] = (0, 0, 0, 255)
    """load_op이 CLEAR일 때 사용할 0~255 범위의 RGBA 초기화 색상."""


@dataclass(frozen=True, slots=True)
class GPUDepthStencilTargetOptions:
    """렌더 패스의 깊이·스텐실 출력 타깃 동작을 정의합니다."""

    target: GPUTarget
    """깊이·스텐실 출력을 기록할 타깃."""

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


class GPURenderPass(GPUPassBase[wgpu.GPURenderPassEncoder]):
    """래스터 파이프라인, 버퍼·샘플러·유니폼 바인딩과 그리기 명령을 기록합니다."""

    def __init__(
        self,
        handle: wgpu.GPURenderPassEncoder,
        bindings: GPUBindingState,
        color_target: GPUTarget,
        depth_target: GPUTarget | None = None,
    ) -> None:
        """활성 네이티브 렌더 패스 핸들과 바인딩 상태로 초기화합니다.

        Args:
            handle: 활성 wgpu 렌더 패스 인코더
            bindings: 해당 패스에서 사용할 리소스 바인딩 상태
            color_target: 해당 패스가 출력하는 컬러 타깃
            depth_target: 해당 패스가 사용하는 깊이·스텐실 타깃
        """
        super().__init__(handle)
        self._color_target: GPUTarget = color_target
        self._depth_target: GPUTarget | None = depth_target
        self._bindings: GPUBindingState = bindings

    @property
    def color_target(self) -> GPUTarget:
        """해당 패스가 출력하는 컬러 타깃을 반환합니다."""
        return self._color_target

    @property
    def depth_target(self) -> GPUTarget | None:
        """해당 패스의 깊이·스텐실 타깃을 반환하며, 사용하지 않으면 None입니다."""
        return self._depth_target

    def bind_pipeline(self, pipeline: GPUGraphicsPipeline) -> None:
        """이후 그리기에 사용할 그래픽스 파이프라인을 바인딩합니다.

        Args:
            pipeline: 출력 타깃 형식과 호환되는 그래픽스 파이프라인

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 파이프라인이 해제된 경우
        """
        self._native_handle.set_pipeline(pipeline._native_pipeline)
        self._bindings.set_layout(pipeline._binding_layout)

    def set_viewport(self, viewport: GPUViewport) -> None:
        """클립 공간을 화면 픽셀 좌표로 매핑할 뷰포트를 설정합니다.

        Args:
            viewport: 적용할 뷰포트 영역과 깊이 범위

        Raises:
            RuntimeError: 패스가 이미 종료된 경우
        """
        self._native_handle.set_viewport(
            viewport.x,
            viewport.y,
            viewport.width,
            viewport.height,
            viewport.min_depth,
            viewport.max_depth,
        )

    def set_scissor(self, rect: GPURect) -> None:
        """그리기를 허용할 픽셀 시저 영역을 설정합니다.

        Args:
            rect: 렌더링을 제한할 정수 픽셀 사각형

        Raises:
            RuntimeError: 패스가 이미 종료된 경우
        """
        self._native_handle.set_scissor_rect(rect.x, rect.y, rect.width, rect.height)

    def bind_vertex_buffers(self, first_slot: int, bindings: Sequence[tuple[GPUBuffer, int]]) -> None:
        """지정한 슬롯부터 하나 이상의 (버퍼, 오프셋) 쌍을 정점 버퍼로 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 정점 버퍼 슬롯 번호
            bindings: 순서대로 연결할 (정점 버퍼, 바이트 오프셋) 목록

        Raises:
            ValueError: 슬롯 번호가 음수이거나 오프셋이 0 이상인 4의 배수가 아닌 경우
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        handle: wgpu.GPURenderPassEncoder = self._native_handle
        if first_slot < 0:
            raise ValueError("바인딩 슬롯 번호는 0 이상이어야 합니다.")

        if not bindings:
            return

        for _buffer, offset in bindings:
            if offset < 0 or offset % 4 != 0:
                raise ValueError("정점 버퍼 오프셋은 0 이상인 4의 배수여야 합니다.")

        for slot, (buffer, offset) in enumerate(bindings, first_slot):
            handle.set_vertex_buffer(slot, buffer._native_buffer, offset)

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
            ValueError: 오프셋이 음수이거나 인덱스 원소 크기의 배수가 아닌 경우
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        handle: wgpu.GPURenderPassEncoder = self._native_handle
        if offset < 0 or offset % element_size.byte_size != 0:
            raise ValueError("인덱스 버퍼 오프셋은 0 이상이며 인덱스 원소 크기의 배수여야 합니다.")

        handle.set_index_buffer(buffer._native_buffer, element_size._to_wgpu(), offset)

    def bind_fragment_samplers(
        self,
        first_slot: int,
        bindings: Sequence[tuple[GPUTexture, GPUSampler]],
    ) -> None:
        """지정한 슬롯부터 프래그먼트 셰이더 텍스처·샘플러 쌍을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 프래그먼트 샘플러 슬롯 번호
            bindings: 순서대로 연결할 (2차원 텍스처, 샘플러) 쌍 목록

        Raises:
            ValueError: 슬롯 번호가 0~15 범위를 벗어난 경우
            RuntimeError: 패스가 이미 종료되었거나 리소스가 해제된 경우
        """
        self._require_open()
        if first_slot < 0 or first_slot + len(bindings) > MAX_SAMPLER_SLOTS:
            raise ValueError(f"텍스처·샘플러 슬롯 번호는 0 이상 {MAX_SAMPLER_SLOTS} 미만이어야 합니다.")

        for slot, (texture, sampler) in enumerate(bindings, first_slot):
            self._bindings.set_resource(FRAGMENT_RESOURCE_GROUP, slot * 2, texture._native_sampled_view)
            self._bindings.set_resource(FRAGMENT_RESOURCE_GROUP, slot * 2 + 1, sampler._native_sampler)

    def bind_vertex_storage_buffers(self, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        """정점 셰이더에 읽기 전용 저장 버퍼 목록을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 저장 버퍼 슬롯 번호
            buffers: 순서대로 연결할 읽기 전용 저장 버퍼 목록

        Raises:
            ValueError: 슬롯 번호가 음수인 경우
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        self._bind_storage_buffers(VERTEX_RESOURCE_GROUP, first_slot, buffers)

    def bind_fragment_storage_buffers(self, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        """프래그먼트 셰이더에 읽기 전용 저장 버퍼 목록을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 저장 버퍼 슬롯 번호
            buffers: 순서대로 연결할 읽기 전용 저장 버퍼 목록

        Raises:
            ValueError: 슬롯 번호가 음수인 경우
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        self._bind_storage_buffers(FRAGMENT_RESOURCE_GROUP, first_slot, buffers)

    def push_vertex_uniform_data(self, slot: int, data: bytes) -> None:
        """정점 셰이더 유니폼 슬롯에 바이트 데이터를 전달합니다.

        Args:
            slot: 정점 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 슬롯 번호가 0~3 범위를 벗어났거나 데이터가 비어 있거나 최대 크기를 넘는 경우
            RuntimeError: 패스가 이미 종료된 경우
        """
        self._require_open()
        self._bindings.push_uniform(VERTEX_UNIFORM_GROUP, slot, data)

    def push_fragment_uniform_data(self, slot: int, data: bytes) -> None:
        """프래그먼트 셰이더 유니폼 슬롯에 바이트 데이터를 전달합니다.

        Args:
            slot: 프래그먼트 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 슬롯 번호가 0~3 범위를 벗어났거나 데이터가 비어 있거나 최대 크기를 넘는 경우
            RuntimeError: 패스가 이미 종료된 경우
        """
        self._require_open()
        self._bindings.push_uniform(FRAGMENT_UNIFORM_GROUP, slot, data)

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
            ValueError: 정점·인스턴스 수가 양수가 아니거나 시작 번호가 음수인 경우
            RuntimeError: 패스가 종료되었거나 파이프라인 또는 셰이더가 사용하는 리소스가 바인딩되지 않은 경우
        """
        handle: wgpu.GPURenderPassEncoder = self._require_draw()
        if vertex_count <= 0 or instance_count <= 0:
            raise ValueError("정점 수와 인스턴스 수는 양수여야 합니다.")

        if first_vertex < 0 or first_instance < 0:
            raise ValueError("시작 정점과 시작 인스턴스 번호는 0 이상이어야 합니다.")

        self._bindings.apply(handle)
        handle.draw(vertex_count, instance_count, first_vertex, first_instance)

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
            ValueError: 인덱스·인스턴스 수가 양수가 아니거나 시작 번호가 음수인 경우
            RuntimeError: 패스가 종료되었거나 파이프라인 또는 셰이더가 사용하는 리소스가 바인딩되지 않은 경우
        """
        handle: wgpu.GPURenderPassEncoder = self._require_draw()
        if index_count <= 0 or instance_count <= 0:
            raise ValueError("인덱스 수와 인스턴스 수는 양수여야 합니다.")

        if first_index < 0 or first_instance < 0:
            raise ValueError("시작 인덱스와 시작 인스턴스 번호는 0 이상이어야 합니다.")

        self._bindings.apply(handle)
        handle.draw_indexed(index_count, instance_count, first_index, vertex_offset, first_instance)

    @override
    def _end(self) -> None:
        handle: wgpu.GPURenderPassEncoder = self._native_handle
        self._handle = None
        handle.end()

    def _bind_storage_buffers(self, group: int, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        self._require_open()
        if first_slot < 0:
            raise ValueError("바인딩 슬롯 번호는 0 이상이어야 합니다.")

        for number, buffer in enumerate(buffers, STORAGE_BINDING_OFFSET + first_slot):
            self._bindings.set_resource(group, number, buffer._native_buffer)

    def _require_draw(self) -> wgpu.GPURenderPassEncoder:
        handle: wgpu.GPURenderPassEncoder = self._native_handle
        if not self._bindings.has_pipeline:
            raise RuntimeError("그리기 명령 전에 그래픽스 파이프라인을 바인딩해야 합니다.")

        return handle


class GPUComputePass(GPUPassBase[wgpu.GPUComputePassEncoder]):
    """컴퓨트 파이프라인, 저장 버퍼, 유니폼을 바인딩하고 디스패치를 기록합니다."""

    def __init__(self, handle: wgpu.GPUComputePassEncoder, bindings: GPUBindingState) -> None:
        """활성 네이티브 컴퓨트 패스 핸들과 바인딩 상태로 초기화합니다.

        Args:
            handle: 활성 wgpu 컴퓨트 패스 인코더
            bindings: 해당 패스에서 사용할 리소스 바인딩 상태
        """
        super().__init__(handle)
        self._bindings: GPUBindingState = bindings

    def bind_pipeline(self, pipeline: GPUComputePipeline) -> None:
        """실행할 컴퓨트 파이프라인을 바인딩합니다.

        Args:
            pipeline: 디스패치에 사용할 컴퓨트 파이프라인

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 파이프라인이 해제된 경우
        """
        self._native_handle.set_pipeline(pipeline._native_pipeline)
        self._bindings.set_layout(pipeline._binding_layout)

    def bind_storage_buffers(self, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        """컴퓨트 셰이더에 읽기 전용 저장 버퍼 목록을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 저장 버퍼 슬롯 번호
            buffers: 순서대로 연결할 읽기 전용 저장 버퍼 목록

        Raises:
            ValueError: 슬롯 번호가 음수인 경우
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        self._require_open()
        if first_slot < 0:
            raise ValueError("바인딩 슬롯 번호는 0 이상이어야 합니다.")

        for number, buffer in enumerate(buffers, STORAGE_BINDING_OFFSET + first_slot):
            self._bindings.set_resource(COMPUTE_RESOURCE_GROUP, number, buffer._native_buffer)

    def push_uniform_data(self, slot: int, data: bytes) -> None:
        """컴퓨트 셰이더 유니폼 슬롯에 바이트 데이터를 전달합니다.

        Args:
            slot: 컴퓨트 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 슬롯 번호가 0~3 범위를 벗어났거나 데이터가 비어 있거나 최대 크기를 넘는 경우
            RuntimeError: 패스가 이미 종료된 경우
        """
        self._require_open()
        self._bindings.push_uniform(COMPUTE_UNIFORM_GROUP, slot, data)

    def dispatch(self, groups_x: int, groups_y: int = 1, groups_z: int = 1) -> None:
        """지정한 그룹 수로 컴퓨트 셰이더를 디스패치합니다.

        Args:
            groups_x: X축 워크그룹 수
            groups_y: Y축 워크그룹 수
            groups_z: Z축 워크그룹 수

        Raises:
            RuntimeError: 패스가 종료되었거나 파이프라인 또는 셰이더가 사용하는 리소스가 바인딩되지 않은 경우
            ValueError: 워크그룹 수 중 하나라도 양수가 아닌 경우
        """
        handle: wgpu.GPUComputePassEncoder = self._native_handle
        if not self._bindings.has_pipeline:
            raise RuntimeError("디스패치 전에 컴퓨트 파이프라인을 바인딩해야 합니다.")

        if groups_x <= 0 or groups_y <= 0 or groups_z <= 0:
            raise ValueError("디스패치 워크그룹 수는 모두 양수여야 합니다.")

        self._bindings.apply(handle)
        handle.dispatch_workgroups(groups_x, groups_y, groups_z)

    @override
    def _end(self) -> None:
        handle: wgpu.GPUComputePassEncoder = self._native_handle
        self._handle = None
        handle.end()


@dataclass(frozen=True, slots=True)
class GPUTransferBufferLocation:
    """버퍼 업로드·다운로드 시 전송 버퍼 측 위치를 정의합니다."""

    transfer_buffer: GPUTransferBuffer
    """데이터를 읽거나 기록할 전송 버퍼."""

    offset: int = 0
    """전송 버퍼 시작 기준 바이트 오프셋."""


@dataclass(frozen=True, slots=True)
class GPUBufferLocation:
    """버퍼 복사·전송의 GPU 버퍼 측 위치를 정의합니다."""

    buffer: GPUBuffer
    """대상 GPU 버퍼."""

    offset: int = 0
    """버퍼 시작 기준 바이트 오프셋."""


@dataclass(frozen=True, slots=True)
class GPUTextureTransferInfo:
    """텍스처 업로드·다운로드 시 전송 버퍼 측 데이터 레이아웃을 정의합니다."""

    transfer_buffer: GPUTransferBuffer
    """데이터를 읽거나 기록할 전송 버퍼."""

    offset: int = 0
    """전송 버퍼 시작 기준 바이트 오프셋."""

    pixels_per_row: int = 0
    """행 간격 픽셀 수(0이면 복사 너비 사용)."""

    rows_per_layer: int = 0
    """레이어당 행 수(0이면 복사 높이 사용)."""


@dataclass(frozen=True, slots=True)
class GPUTextureLocation:
    """텍스처 복사·전송의 시작 위치와 서브리소스를 정의합니다."""

    texture: GPUTexture
    """대상 GPU 텍스처."""

    x: int = 0
    """시작 X 픽셀 좌표."""

    y: int = 0
    """시작 Y 픽셀 좌표."""

    z: int = 0
    """시작 Z 픽셀 좌표."""

    mip_level: int = 0
    """대상 밉맵 레벨."""

    layer: int = 0
    """대상 텍스처 배열 레이어."""


class GPUCopyPass(GPUPassBase[wgpu.GPUCommandEncoder]):
    """전송 버퍼와 GPU 버퍼·텍스처 간의 업로드, 다운로드, 복사 명령을 기록합니다."""

    _TEXTURE_ROW_ALIGNMENT: ClassVar[int] = 256
    """여러 행을 한 번에 복사할 때 wgpu가 행 간격에 요구하는 바이트 정렬."""

    def __init__(self, handle: wgpu.GPUCommandEncoder) -> None:
        """복사 명령을 기록할 명령 인코더로 초기화합니다.

        Args:
            handle: 소속 명령 버퍼의 wgpu 명령 인코더
        """
        super().__init__(handle)

    def upload_buffer(
        self,
        source: GPUTransferBufferLocation,
        destination: GPUBufferLocation,
        size: int,
    ) -> None:
        """전송 버퍼 데이터를 GPU 버퍼로 업로드합니다.

        Args:
            source: 데이터를 읽을 업로드용 전송 버퍼 위치
            destination: 데이터를 받을 GPU 버퍼 위치
            size: 업로드할 바이트 수

        Raises:
            ValueError: 용도가 UPLOAD가 아니거나 오프셋·크기의 범위 또는 정렬이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            오프셋은 4의 배수여야 하며, 대상 버퍼의 끝까지 쓰는 경우가 아니면 크기도 4의 배수여야 합니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if source.transfer_buffer.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼만 버퍼 업로드에 사용할 수 있습니다.")

        source.transfer_buffer._validate_range(source.offset, size)
        destination.buffer._validate_copy_range(destination.offset, size)
        self._copy_native_buffer(
            handle,
            source.transfer_buffer._native_buffer,
            source.offset,
            destination.buffer._native_buffer,
            destination.offset,
            size,
        )

    def download_buffer(
        self,
        source: GPUBufferLocation,
        destination: GPUTransferBufferLocation,
        size: int,
    ) -> None:
        """GPU 버퍼 데이터를 다운로드용 전송 버퍼로 복사합니다.

        Args:
            source: 데이터를 읽을 GPU 버퍼 위치
            destination: 데이터를 받을 다운로드용 전송 버퍼 위치
            size: 다운로드할 바이트 수

        Raises:
            ValueError: 용도가 DOWNLOAD가 아니거나 오프셋·크기의 범위 또는 정렬이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            오프셋은 4의 배수여야 하며, 대상 버퍼의 끝까지 쓰는 경우가 아니면 크기도 4의 배수여야 합니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if destination.transfer_buffer.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼만 버퍼 다운로드에 사용할 수 있습니다.")

        source.buffer._validate_range(source.offset, size)
        destination.transfer_buffer._validate_copy_range(destination.offset, size)
        self._copy_native_buffer(
            handle,
            source.buffer._native_buffer,
            source.offset,
            destination.transfer_buffer._native_buffer,
            destination.offset,
            size,
        )

    def copy_buffer(
        self,
        source: GPUBufferLocation,
        destination: GPUBufferLocation,
        size: int,
    ) -> None:
        """GPU 버퍼의 지정 바이트 범위를 다른 GPU 버퍼로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 GPU 버퍼 위치
            destination: 데이터를 받을 대상 GPU 버퍼 위치
            size: 복사할 바이트 수

        Raises:
            ValueError: 원본과 대상이 같은 버퍼이거나 오프셋·크기의 범위 또는 정렬이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            오프셋은 4의 배수여야 하며, 대상 버퍼의 끝까지 쓰는 경우가 아니면 크기도 4의 배수여야 합니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if source.buffer is destination.buffer:
            raise ValueError("같은 GPU 버퍼 안에서는 복사할 수 없습니다.")

        source.buffer._validate_range(source.offset, size)
        destination.buffer._validate_copy_range(destination.offset, size)
        self._copy_native_buffer(
            handle,
            source.buffer._native_buffer,
            source.offset,
            destination.buffer._native_buffer,
            destination.offset,
            size,
        )

    def upload_texture(
        self,
        source: GPUTextureTransferInfo,
        destination: GPUTextureLocation,
        size: tuple[int, int, int],
    ) -> None:
        """전송 버퍼의 픽셀 데이터를 GPU 텍스처 영역으로 업로드합니다.

        Args:
            source: 픽셀 데이터를 보관한 업로드용 전송 정보
            destination: 데이터를 기록할 텍스처 시작 위치
            size: 업로드할 영역의 (너비, 높이, 깊이) 픽셀 크기

        Raises:
            ValueError: 전송 버퍼 용도·오프셋 또는 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            행 간격이 256바이트의 배수가 아니면 행마다 나누어 복사하므로 큰 텍스처에서는 배수로 맞추는 편이 빠릅니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if source.transfer_buffer.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼만 텍스처 업로드에 사용할 수 있습니다.")

        self._validate_texture_region(destination, size)
        for layout, origin, extent in self._split_texture_copy(source, destination, size):
            handle.copy_buffer_to_texture(
                layout,
                wgpu.TexelCopyTextureInfo(
                    texture=destination.texture._native_texture, mip_level=destination.mip_level, origin=origin
                ),
                extent,
            )

    def download_texture(
        self,
        source: GPUTextureLocation,
        destination: GPUTextureTransferInfo,
        size: tuple[int, int, int],
    ) -> None:
        """GPU 텍스처 영역을 다운로드용 전송 버퍼로 복사합니다.

        Args:
            source: 픽셀 데이터를 읽을 텍스처 시작 위치
            destination: 데이터를 받을 다운로드용 전송 정보
            size: 다운로드할 영역의 (너비, 높이, 깊이) 픽셀 크기

        Raises:
            ValueError: 전송 버퍼 용도·오프셋 또는 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            행 간격이 256바이트의 배수가 아니면 행마다 나누어 복사하므로 큰 텍스처에서는 배수로 맞추는 편이 빠릅니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if destination.transfer_buffer.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼만 텍스처 다운로드에 사용할 수 있습니다.")

        self._validate_texture_region(source, size)
        for layout, origin, extent in self._split_texture_copy(destination, source, size):
            handle.copy_texture_to_buffer(
                wgpu.TexelCopyTextureInfo(
                    texture=source.texture._native_texture, mip_level=source.mip_level, origin=origin
                ),
                layout,
                extent,
            )

    def copy_texture(
        self,
        source: GPUTextureLocation,
        destination: GPUTextureLocation,
        size: tuple[int, int, int],
    ) -> None:
        """원본 텍스처 영역을 대상 텍스처의 지정 위치로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 텍스처 시작 위치
            destination: 데이터를 기록할 대상 텍스처 시작 위치
            size: 복사할 영역의 (너비, 높이, 깊이) 픽셀 크기

        Raises:
            ValueError: 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        self._validate_texture_region(source, size)
        self._validate_texture_region(destination, size)
        native_source, native_destination = (
            wgpu.TexelCopyTextureInfo(
                texture=location.texture._native_texture,
                mip_level=location.mip_level,
                origin=self._get_texture_origin(location),
            )
            for location in (source, destination)
        )
        handle.copy_texture_to_texture(native_source, native_destination, size)

    @override
    def _end(self) -> None:
        # wgpu의 복사 명령은 별도 패스 없이 인코더에 바로 기록되므로 참조만 비웁니다.
        self._handle = None

    @staticmethod
    def _copy_native_buffer(
        encoder: wgpu.GPUCommandEncoder,
        source: wgpu.GPUBuffer,
        source_offset: int,
        destination: wgpu.GPUBuffer,
        destination_offset: int,
        size: int,
    ) -> None:
        if source_offset % 4 != 0:
            raise ValueError("원본 버퍼 오프셋은 4의 배수여야 합니다.")

        try:
            encoder.copy_buffer_to_buffer(
                source, source_offset, destination, destination_offset, _align_copy_size(size)
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 버퍼 복사 기록에 실패했습니다. {error}") from error

    @staticmethod
    def _get_texture_origin(location: GPUTextureLocation) -> tuple[int, int, int]:
        # wgpu는 배열 레이어와 3차원 깊이를 모두 원점의 세 번째 좌표로 지정합니다.
        is_volume: bool = location.texture.texture_type is GPUTextureType.TEXTURE_3D
        return location.x, location.y, location.z if is_volume else location.layer

    @classmethod
    def _split_texture_copy(
        cls,
        info: GPUTextureTransferInfo,
        location: GPUTextureLocation,
        size: tuple[int, int, int],
    ) -> list[tuple[wgpu.TexelCopyBufferInfo, tuple[int, int, int], tuple[int, int, int]]]:
        width, height, depth = size
        pixel_size: int = location.texture.texture_format._transfer_pixel_size
        pixels_per_row: int = info.pixels_per_row or width
        rows_per_layer: int = info.rows_per_layer or height
        if pixels_per_row < width or rows_per_layer < height:
            raise ValueError("전송 버퍼의 행 간격과 레이어 행 수는 복사할 영역보다 작을 수 없습니다.")

        if info.offset < 0 or info.offset % _COPY_ALIGNMENT != 0:
            raise ValueError(f"전송 버퍼 오프셋은 0 이상인 {_COPY_ALIGNMENT}의 배수여야 합니다.")

        row_pitch: int = pixels_per_row * pixel_size
        layer_pitch: int = row_pitch * rows_per_layer
        used_size: int = layer_pitch * (depth - 1) + row_pitch * (height - 1) + width * pixel_size
        info.transfer_buffer._validate_range(info.offset, used_size)
        buffer: wgpu.GPUBuffer = info.transfer_buffer._native_buffer
        x, y, z = cls._get_texture_origin(location)
        if row_pitch % cls._TEXTURE_ROW_ALIGNMENT == 0:
            layout: wgpu.TexelCopyBufferInfo = wgpu.TexelCopyBufferInfo(
                buffer=buffer, offset=info.offset, bytes_per_row=row_pitch, rows_per_image=rows_per_layer
            )
            return [(layout, (x, y, z), size)]

        if row_pitch % _COPY_ALIGNMENT != 0 and (height > 1 or depth > 1):
            raise ValueError(f"전송 버퍼의 행 간격은 {_COPY_ALIGNMENT}바이트의 배수여야 합니다.")

        # 한 행만 복사하면 행 간격은 쓰이지 않으므로, 한 행씩 나누고 정렬 조건을 만족하는 값을 전달합니다.
        aligned_pitch: int = -(-row_pitch // cls._TEXTURE_ROW_ALIGNMENT) * cls._TEXTURE_ROW_ALIGNMENT
        return [
            (
                wgpu.TexelCopyBufferInfo(
                    buffer=buffer,
                    offset=info.offset + layer_pitch * layer + row_pitch * row,
                    bytes_per_row=aligned_pitch,
                    rows_per_image=1,
                ),
                (x, y + row, z + layer),
                (width, 1, 1),
            )
            for layer in range(depth)
            for row in range(height)
        ]

    @staticmethod
    def _validate_texture_region(location: GPUTextureLocation, size: tuple[int, int, int]) -> None:
        width, height, depth = size
        if width <= 0 or height <= 0 or depth <= 0:
            raise ValueError("텍스처 복사 너비·높이·깊이는 양수여야 합니다.")

        if location.x < 0 or location.y < 0 or location.z < 0 or location.mip_level < 0 or location.layer < 0:
            raise ValueError("텍스처 좌표·밉맵 레벨·레이어는 0 이상이어야 합니다.")

        texture: GPUTexture = location.texture
        if location.mip_level >= texture.num_levels:
            raise ValueError("텍스처 밉맵 레벨이 유효 범위를 벗어났습니다.")

        mip_width: int = max(1, texture.width >> location.mip_level)
        mip_height: int = max(1, texture.height >> location.mip_level)
        if location.x + width > mip_width or location.y + height > mip_height:
            raise ValueError("텍스처 복사 영역이 해당 밉맵 레벨의 크기를 벗어났습니다.")

        if texture.texture_type is GPUTextureType.TEXTURE_3D:
            if location.layer != 0:
                raise ValueError("3차원 텍스처의 레이어 인덱스는 0이어야 합니다.")

            mip_depth: int = max(1, texture.depth >> location.mip_level)
            if location.z + depth > mip_depth:
                raise ValueError("3차원 텍스처 복사 깊이가 해당 밉맵 레벨의 깊이를 벗어났습니다.")
            return

        if location.z != 0 or depth != 1:
            raise ValueError("2차원·큐브맵 계열 텍스처의 Z 좌표는 0, 깊이는 1이어야 합니다.")

        if location.layer >= texture.layer_count:
            raise ValueError("텍스처 레이어가 유효 범위를 벗어났습니다.")
