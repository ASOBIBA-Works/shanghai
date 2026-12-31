"""GPU 그래픽스 파이프라인 상태 객체와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, override

from .gpu_buffer import GPUIndexElementSize
from .gpu_resource import GPUResource
from .gpu_texture import GPUTextureFormat

if TYPE_CHECKING:
    import wgpu

    from .gpu_binding_state import GPUPipelineBindingLayout
    from .gpu_device import GPUDevice
    from .gpu_shader import GPUShader


class GPUPrimitiveTopology(Enum):
    """정점 데이터를 도형으로 조립하는 방식을 정의합니다."""

    TRIANGLE_LIST = auto()
    """연속된 3개의 정점마다 삼각형을 구성함을 의미합니다."""

    TRIANGLE_STRIP = auto()
    """이전 정점과 이어서 삼각형 띠를 구성함을 의미합니다."""

    LINE_LIST = auto()
    """연속된 2개의 정점마다 선분을 구성함을 의미합니다."""

    LINE_STRIP = auto()
    """연속된 정점을 연결해 선 띠를 구성함을 의미합니다."""

    POINT_LIST = auto()
    """각 정점을 독립된 점으로 그림을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUPrimitiveTopology.TRIANGLE_LIST:
                return "triangle-list"
            case GPUPrimitiveTopology.TRIANGLE_STRIP:
                return "triangle-strip"
            case GPUPrimitiveTopology.LINE_LIST:
                return "line-list"
            case GPUPrimitiveTopology.LINE_STRIP:
                return "line-strip"
            case GPUPrimitiveTopology.POINT_LIST:
                return "point-list"


class GPUFillMode(Enum):
    """삼각형 래스터화 채움 방식을 정의합니다."""

    FILL = auto()
    """삼각형 내부를 채워 그림을 의미합니다."""

    LINE = auto()
    """삼각형 외곽선을 와이어프레임으로 그림을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUFillMode.FILL:
                return "Fill"
            case GPUFillMode.LINE:
                return "Line"


class GPUCullMode(Enum):
    """삼각형 면 제거 기준을 정의합니다."""

    NONE = auto()
    """앞면과 뒷면을 모두 그림을 의미합니다."""

    FRONT = auto()
    """앞면을 제거함을 의미합니다."""

    BACK = auto()
    """뒷면을 제거함을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUCullMode.NONE:
                return "none"
            case GPUCullMode.FRONT:
                return "front"
            case GPUCullMode.BACK:
                return "back"


class GPUFrontFace(Enum):
    """삼각형 앞면의 정점 감기 방향을 정의합니다."""

    COUNTER_CLOCKWISE = auto()
    """반시계 방향을 앞면으로 간주함을 의미합니다."""

    CLOCKWISE = auto()
    """시계 방향을 앞면으로 간주함을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUFrontFace.COUNTER_CLOCKWISE:
                return "ccw"
            case GPUFrontFace.CLOCKWISE:
                return "cw"


class GPUCompareOp(Enum):
    """깊이 및 스텐실 비교 연산을 정의합니다."""

    INVALID = auto()
    """유효하지 않은 비교 연산을 의미합니다."""

    NEVER = auto()
    """항상 실패함을 의미합니다."""

    LESS = auto()
    """기존 값보다 작을 때 통과함을 의미합니다."""

    EQUAL = auto()
    """기존 값과 같을 때 통과함을 의미합니다."""

    LESS_OR_EQUAL = auto()
    """기존 값보다 작거나 같을 때 통과함을 의미합니다."""

    GREATER = auto()
    """기존 값보다 클 때 통과함을 의미합니다."""

    NOT_EQUAL = auto()
    """기존 값과 다를 때 통과함을 의미합니다."""

    GREATER_OR_EQUAL = auto()
    """기존 값보다 크거나 같을 때 통과함을 의미합니다."""

    ALWAYS = auto()
    """항상 통과함을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUCompareOp.NEVER:
                return "never"
            case GPUCompareOp.LESS:
                return "less"
            case GPUCompareOp.EQUAL:
                return "equal"
            case GPUCompareOp.LESS_OR_EQUAL:
                return "less-equal"
            case GPUCompareOp.GREATER:
                return "greater"
            case GPUCompareOp.NOT_EQUAL:
                return "not-equal"
            case GPUCompareOp.GREATER_OR_EQUAL:
                return "greater-equal"
            case GPUCompareOp.ALWAYS:
                return "always"
            case _:
                raise ValueError(f"wgpu에서 지원하지 않는 열거형 값입니다: {self}")


class GPUBlendFactor(Enum):
    """색상 블렌딩 계수를 정의합니다."""

    ZERO = auto()
    """0 계수를 의미합니다."""

    ONE = auto()
    """1 계수를 의미합니다."""

    SRC_COLOR = auto()
    """원본 색상 계수를 의미합니다."""

    ONE_MINUS_SRC_COLOR = auto()
    """1에서 원본 색상을 뺀 계수를 의미합니다."""

    DST_COLOR = auto()
    """대상 색상 계수를 의미합니다."""

    ONE_MINUS_DST_COLOR = auto()
    """1에서 대상 색상을 뺀 계수를 의미합니다."""

    SRC_ALPHA = auto()
    """원본 알파 계수를 의미합니다."""

    ONE_MINUS_SRC_ALPHA = auto()
    """1에서 원본 알파를 뺀 계수를 의미합니다."""

    DST_ALPHA = auto()
    """대상 알파 계수를 의미합니다."""

    ONE_MINUS_DST_ALPHA = auto()
    """1에서 대상 알파를 뺀 계수를 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUBlendFactor.ZERO:
                return "zero"
            case GPUBlendFactor.ONE:
                return "one"
            case GPUBlendFactor.SRC_COLOR:
                return "src"
            case GPUBlendFactor.ONE_MINUS_SRC_COLOR:
                return "one-minus-src"
            case GPUBlendFactor.DST_COLOR:
                return "dst"
            case GPUBlendFactor.ONE_MINUS_DST_COLOR:
                return "one-minus-dst"
            case GPUBlendFactor.SRC_ALPHA:
                return "src-alpha"
            case GPUBlendFactor.ONE_MINUS_SRC_ALPHA:
                return "one-minus-src-alpha"
            case GPUBlendFactor.DST_ALPHA:
                return "dst-alpha"
            case GPUBlendFactor.ONE_MINUS_DST_ALPHA:
                return "one-minus-dst-alpha"


class GPUBlendOp(Enum):
    """색상 블렌딩 연산을 정의합니다."""

    ADD = auto()
    """원본과 대상을 더함을 의미합니다."""

    SUBTRACT = auto()
    """원본에서 대상을 뺌을 의미합니다."""

    REVERSE_SUBTRACT = auto()
    """대상에서 원본을 뺌을 의미합니다."""

    MIN = auto()
    """두 값 중 최솟값을 취함을 의미합니다."""

    MAX = auto()
    """두 값 중 최댓값을 취함을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUBlendOp.ADD:
                return "add"
            case GPUBlendOp.SUBTRACT:
                return "subtract"
            case GPUBlendOp.REVERSE_SUBTRACT:
                return "reverse-subtract"
            case GPUBlendOp.MIN:
                return "min"
            case GPUBlendOp.MAX:
                return "max"


class GPUVertexElementFormat(Enum):
    """정점 속성의 데이터 형식을 정의합니다."""

    FLOAT = auto()
    """32비트 부동소수점 1개를 의미합니다."""

    FLOAT2 = auto()
    """32비트 부동소수점 2개를 의미합니다."""

    FLOAT3 = auto()
    """32비트 부동소수점 3개를 의미합니다."""

    FLOAT4 = auto()
    """32비트 부동소수점 4개를 의미합니다."""

    UBYTE4_NORM = auto()
    """부호 없는 8비트 정수 4개 정규화 형식을 의미합니다."""

    @property
    def byte_size(self) -> int:
        """속성 하나가 차지하는 바이트 크기를 반환합니다."""
        sizes: dict[GPUVertexElementFormat, int] = {
            GPUVertexElementFormat.FLOAT: 4,
            GPUVertexElementFormat.FLOAT2: 8,
            GPUVertexElementFormat.FLOAT3: 12,
            GPUVertexElementFormat.FLOAT4: 16,
            GPUVertexElementFormat.UBYTE4_NORM: 4,
        }
        return sizes[self]

    def _to_wgpu(self) -> str:
        match self:
            case GPUVertexElementFormat.FLOAT:
                return "float32"
            case GPUVertexElementFormat.FLOAT2:
                return "float32x2"
            case GPUVertexElementFormat.FLOAT3:
                return "float32x3"
            case GPUVertexElementFormat.FLOAT4:
                return "float32x4"
            case GPUVertexElementFormat.UBYTE4_NORM:
                return "unorm8x4"


class GPUVertexInputRate(Enum):
    """정점 버퍼 데이터가 갱신되는 주기를 정의합니다."""

    VERTEX = auto()
    """정점마다 다음 데이터를 읽음을 의미합니다."""

    INSTANCE = auto()
    """인스턴스마다 다음 데이터를 읽음을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUVertexInputRate.VERTEX:
                return "vertex"
            case GPUVertexInputRate.INSTANCE:
                return "instance"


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
