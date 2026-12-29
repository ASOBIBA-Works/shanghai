"""GPU 그래픽스 파이프라인 상태 객체와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from .gpu_resource import GPUResource
from .gpu_types import (
    GPUBlendFactor,
    GPUBlendOp,
    GPUCompareOp,
    GPUCullMode,
    GPUFillMode,
    GPUFrontFace,
    GPUIndexElementSize,
    GPUPrimitiveTopology,
    GPUTextureFormat,
    GPUVertexElementFormat,
    GPUVertexInputRate,
)

if TYPE_CHECKING:
    import wgpu

    from .gpu_binding_state import GPUPipelineBindingLayout
    from .gpu_device import GPUDevice
    from .gpu_shader import GPUShader


@dataclass(frozen=True, slots=True)
class GPUVertexBufferDescription:
    """그래픽스 파이프라인의 정점 버퍼 슬롯 레이아웃을 정의합니다."""

    slot: int
    """정점 버퍼 바인딩 슬롯 번호."""

    pitch: int
    """정점(또는 인스턴스) 하나의 바이트 간격."""

    input_rate: GPUVertexInputRate = GPUVertexInputRate.VERTEX
    """버퍼 데이터 갱신 주기."""


@dataclass(frozen=True, slots=True)
class GPUVertexAttribute:
    """셰이더 정점 입력 속성 하나를 정의합니다."""

    location: int
    """셰이더의 입력 위치 번호."""

    buffer_slot: int
    """속성 데이터를 읽을 정점 버퍼 슬롯."""

    element_format: GPUVertexElementFormat
    """속성 데이터 형식."""

    offset: int
    """정점 시작 기준 바이트 오프셋."""


@dataclass(frozen=True, slots=True)
class GPUColorTargetBlendState:
    """컬러 타깃의 블렌딩 상태를 정의합니다."""

    enable_blend: bool = False
    """블렌딩 활성화 여부."""

    src_color_blendfactor: GPUBlendFactor = GPUBlendFactor.ONE
    """원본 색상 블렌딩 계수."""

    dst_color_blendfactor: GPUBlendFactor = GPUBlendFactor.ZERO
    """대상 색상 블렌딩 계수."""

    color_blend_op: GPUBlendOp = GPUBlendOp.ADD
    """색상 블렌딩 연산."""

    src_alpha_blendfactor: GPUBlendFactor = GPUBlendFactor.ONE
    """원본 알파 블렌딩 계수."""

    dst_alpha_blendfactor: GPUBlendFactor = GPUBlendFactor.ZERO
    """대상 알파 블렌딩 계수."""

    alpha_blend_op: GPUBlendOp = GPUBlendOp.ADD
    """알파 블렌딩 연산."""


@dataclass(frozen=True, slots=True)
class GPUColorTargetDescription:
    """그래픽스 파이프라인의 컬러 출력 타깃 설명을 정의합니다."""

    texture_format: GPUTextureFormat
    """컬러 타깃 픽셀 형식."""

    blend_state: GPUColorTargetBlendState = field(default_factory=GPUColorTargetBlendState)
    """해당 타깃의 블렌딩 설정."""


@dataclass(frozen=True, slots=True)
class GPURasterizerState:
    """래스터화 단계의 채움·컬링·깊이 클립 상태를 정의합니다."""

    fill_mode: GPUFillMode = GPUFillMode.FILL
    """도형 채움 방식."""

    cull_mode: GPUCullMode = GPUCullMode.BACK
    """면 제거 기준."""

    front_face: GPUFrontFace = GPUFrontFace.COUNTER_CLOCKWISE
    """앞면 감기 방향."""

    depth_bias_constant_factor: int = 0
    """상수 깊이 바이어스 계수."""

    depth_bias_clamp: float = 0.0
    """깊이 바이어스 최댓값 제한."""

    depth_bias_slope_factor: float = 0.0
    """기울기 기반 깊이 바이어스 계수."""

    enable_depth_bias: bool = False
    """깊이 바이어스 활성화 여부."""

    enable_depth_clip: bool = True
    """깊이 클리핑 활성화 여부."""


@dataclass(frozen=True, slots=True)
class GPUDepthStencilState:
    """깊이 테스트 및 쓰기 상태를 정의합니다."""

    compare_op: GPUCompareOp = GPUCompareOp.LESS
    """깊이 비교 연산."""

    enable_depth_test: bool = True
    """깊이 테스트 활성화 여부."""

    enable_depth_write: bool = True
    """깊이 버퍼 쓰기 활성화 여부."""

    enable_stencil_test: bool = False
    """스텐실 테스트 활성화 여부."""


@dataclass(frozen=True, slots=True)
class GPUGraphicsPipelineOptions:
    """그래픽스 파이프라인 생성에 필요한 모든 상태 옵션을 정의합니다."""

    vertex_shader: GPUShader
    """정점 셰이더."""

    fragment_shader: GPUShader
    """프래그먼트 셰이더."""

    color_targets: tuple[GPUColorTargetDescription, ...]
    """컬러 출력 타깃 설명 목록."""

    vertex_buffer_descriptions: tuple[GPUVertexBufferDescription, ...] = ()
    """정점 버퍼 레이아웃 목록."""

    vertex_attributes: tuple[GPUVertexAttribute, ...] = ()
    """정점 입력 속성 목록."""

    primitive_topology: GPUPrimitiveTopology = GPUPrimitiveTopology.TRIANGLE_LIST
    """도형 조립 방식."""

    strip_index_element_size: GPUIndexElementSize | None = None
    """띠 형태의 도형을 인덱스로 그릴 때 사용할 인덱스 원소 크기, 인덱스를 사용하지 않으면 None."""

    rasterizer_state: GPURasterizerState = field(default_factory=GPURasterizerState)
    """래스터화 설정."""

    depth_stencil_state: GPUDepthStencilState = field(default_factory=GPUDepthStencilState)
    """깊이·스텐실 설정."""

    depth_stencil_format: GPUTextureFormat | None = None
    """깊이·스텐실 타깃 형식, 사용하지 않으면 None."""


class GPUGraphicsPipeline(GPUResource):
    """생성된 GPU 그래픽스 파이프라인 상태 객체를 관리합니다."""

    def __init__(self, handle: wgpu.GPURenderPipeline, binding_layout: GPUPipelineBindingLayout) -> None:
        """생성된 네이티브 그래픽스 파이프라인 핸들을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 렌더 파이프라인
            binding_layout: 셰이더가 사용하는 리소스 바인딩 배치
        """
        self._handle: wgpu.GPURenderPipeline | None = handle
        self._binding_layout: GPUPipelineBindingLayout = binding_layout

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 그래픽스 파이프라인 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 그래픽스 파이프라인 핸들을 해제합니다.

        Args:
            device: 해당 파이프라인을 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            이미 기록한 명령은 해당 파이프라인을 해제해도 영향을 받지 않습니다.
        """
        # wgpu 파이프라인에는 destroy()가 없어 참조를 놓으면 네이티브 파이프라인이 해제됩니다.
        self._handle = None

    @property
    def _native_pipeline(self) -> wgpu.GPURenderPipeline:
        if self._handle is None:
            raise RuntimeError("GPU 그래픽스 파이프라인이 이미 해제되었습니다.")

        return self._handle
