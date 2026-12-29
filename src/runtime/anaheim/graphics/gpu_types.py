"""GPU 파이프라인·패스·샘플러에서 공유하는 열거형과 값 타입을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


def _enum_to_wgpu[TEnum: Enum](mapping: dict[TEnum, str], member: TEnum) -> str:
    value: str | None = mapping.get(member)
    if value is None:
        raise ValueError(f"wgpu에서 지원하지 않는 열거형 값입니다: {member}")

    return value


class GPUTextureFormat(Enum):
    """텍스처와 렌더 타깃의 픽셀 형식을 정의합니다."""

    INVALID = auto()
    """유효하지 않은 픽셀 형식을 의미합니다."""

    R8G8B8A8_UNORM = auto()
    """선형 RGBA 8비트 정규화 형식을 의미합니다."""

    B8G8R8A8_UNORM = auto()
    """선형 BGRA 8비트 정규화 형식을 의미합니다."""

    R8G8B8A8_UNORM_SRGB = auto()
    """sRGB RGBA 8비트 정규화 형식을 의미합니다."""

    B8G8R8A8_UNORM_SRGB = auto()
    """sRGB BGRA 8비트 정규화 형식을 의미합니다."""

    D16_UNORM = auto()
    """16비트 정규화 깊이 형식을 의미합니다."""

    D24_UNORM = auto()
    """24비트 정규화 깊이 형식을 의미합니다."""

    D32_FLOAT = auto()
    """32비트 부동소수점 깊이 형식을 의미합니다."""

    D24_UNORM_S8_UINT = auto()
    """24비트 깊이와 8비트 스텐실 혼합 형식을 의미합니다."""

    D32_FLOAT_S8_UINT = auto()
    """32비트 부동소수점 깊이와 8비트 스텐실 혼합 형식을 의미합니다."""

    @property
    def is_depth_format(self) -> bool:
        """깊이 또는 깊이·스텐실 픽셀 형식인지 반환합니다."""
        return self in (
            GPUTextureFormat.D16_UNORM,
            GPUTextureFormat.D24_UNORM,
            GPUTextureFormat.D32_FLOAT,
            GPUTextureFormat.D24_UNORM_S8_UINT,
            GPUTextureFormat.D32_FLOAT_S8_UINT,
        )

    @property
    def has_stencil(self) -> bool:
        """스텐실 성분을 포함하는 픽셀 형식인지 반환합니다."""
        return self in (GPUTextureFormat.D24_UNORM_S8_UINT, GPUTextureFormat.D32_FLOAT_S8_UINT)

    @property
    def _transfer_pixel_size(self) -> int:
        size: int | None = _TRANSFER_PIXEL_SIZES.get(self)
        if size is None:
            raise ValueError(f"버퍼와 주고받을 수 없는 텍스처 형식입니다: {self.name}")

        return size

    @classmethod
    def _from_wgpu(cls, value: str) -> GPUTextureFormat:
        for member, name in _WGPU_TEXTURE_FORMATS.items():
            if name == value:
                return member

        raise ValueError(f"지원하지 않는 wgpu 텍스처 형식입니다: {value}")

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_WGPU_TEXTURE_FORMATS, self)


_WGPU_TEXTURE_FORMATS: dict[GPUTextureFormat, str] = {
    GPUTextureFormat.R8G8B8A8_UNORM: "rgba8unorm",
    GPUTextureFormat.B8G8R8A8_UNORM: "bgra8unorm",
    GPUTextureFormat.R8G8B8A8_UNORM_SRGB: "rgba8unorm-srgb",
    GPUTextureFormat.B8G8R8A8_UNORM_SRGB: "bgra8unorm-srgb",
    GPUTextureFormat.D16_UNORM: "depth16unorm",
    GPUTextureFormat.D24_UNORM: "depth24plus",
    GPUTextureFormat.D32_FLOAT: "depth32float",
    GPUTextureFormat.D24_UNORM_S8_UINT: "depth24plus-stencil8",
    GPUTextureFormat.D32_FLOAT_S8_UINT: "depth32float-stencil8",
}

# 내부 메모리 배치가 정해지지 않은 24비트 깊이와 스텐실 혼합 형식은 wgpu에서 버퍼로 복사할 수 없습니다.
_TRANSFER_PIXEL_SIZES: dict[GPUTextureFormat, int] = {
    GPUTextureFormat.R8G8B8A8_UNORM: 4,
    GPUTextureFormat.B8G8R8A8_UNORM: 4,
    GPUTextureFormat.R8G8B8A8_UNORM_SRGB: 4,
    GPUTextureFormat.B8G8R8A8_UNORM_SRGB: 4,
    GPUTextureFormat.D16_UNORM: 2,
    GPUTextureFormat.D32_FLOAT: 4,
}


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
        return _enum_to_wgpu(_PRIMITIVE_TOPOLOGY_MAP, self)


_PRIMITIVE_TOPOLOGY_MAP: dict[GPUPrimitiveTopology, str] = {
    GPUPrimitiveTopology.TRIANGLE_LIST: "triangle-list",
    GPUPrimitiveTopology.TRIANGLE_STRIP: "triangle-strip",
    GPUPrimitiveTopology.LINE_LIST: "line-list",
    GPUPrimitiveTopology.LINE_STRIP: "line-strip",
    GPUPrimitiveTopology.POINT_LIST: "point-list",
}


class GPUFillMode(Enum):
    """삼각형 래스터화 채움 방식을 정의합니다."""

    FILL = auto()
    """삼각형 내부를 채워 그림을 의미합니다."""

    LINE = auto()
    """삼각형 외곽선을 와이어프레임으로 그림을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_FILL_MODE_MAP, self)


_FILL_MODE_MAP: dict[GPUFillMode, str] = {
    GPUFillMode.FILL: "Fill",
    GPUFillMode.LINE: "Line",
}


class GPUCullMode(Enum):
    """삼각형 면 제거 기준을 정의합니다."""

    NONE = auto()
    """앞면과 뒷면을 모두 그림을 의미합니다."""

    FRONT = auto()
    """앞면을 제거함을 의미합니다."""

    BACK = auto()
    """뒷면을 제거함을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_CULL_MODE_MAP, self)


_CULL_MODE_MAP: dict[GPUCullMode, str] = {
    GPUCullMode.NONE: "none",
    GPUCullMode.FRONT: "front",
    GPUCullMode.BACK: "back",
}


class GPUFrontFace(Enum):
    """삼각형 앞면의 정점 감기 방향을 정의합니다."""

    COUNTER_CLOCKWISE = auto()
    """반시계 방향을 앞면으로 간주함을 의미합니다."""

    CLOCKWISE = auto()
    """시계 방향을 앞면으로 간주함을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_FRONT_FACE_MAP, self)


_FRONT_FACE_MAP: dict[GPUFrontFace, str] = {
    GPUFrontFace.COUNTER_CLOCKWISE: "ccw",
    GPUFrontFace.CLOCKWISE: "cw",
}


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
        return _enum_to_wgpu(_COMPARE_OP_MAP, self)


_COMPARE_OP_MAP: dict[GPUCompareOp, str] = {
    GPUCompareOp.NEVER: "never",
    GPUCompareOp.LESS: "less",
    GPUCompareOp.EQUAL: "equal",
    GPUCompareOp.LESS_OR_EQUAL: "less-equal",
    GPUCompareOp.GREATER: "greater",
    GPUCompareOp.NOT_EQUAL: "not-equal",
    GPUCompareOp.GREATER_OR_EQUAL: "greater-equal",
    GPUCompareOp.ALWAYS: "always",
}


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
        return _enum_to_wgpu(_BLEND_FACTOR_MAP, self)


_BLEND_FACTOR_MAP: dict[GPUBlendFactor, str] = {
    GPUBlendFactor.ZERO: "zero",
    GPUBlendFactor.ONE: "one",
    GPUBlendFactor.SRC_COLOR: "src",
    GPUBlendFactor.ONE_MINUS_SRC_COLOR: "one-minus-src",
    GPUBlendFactor.DST_COLOR: "dst",
    GPUBlendFactor.ONE_MINUS_DST_COLOR: "one-minus-dst",
    GPUBlendFactor.SRC_ALPHA: "src-alpha",
    GPUBlendFactor.ONE_MINUS_SRC_ALPHA: "one-minus-src-alpha",
    GPUBlendFactor.DST_ALPHA: "dst-alpha",
    GPUBlendFactor.ONE_MINUS_DST_ALPHA: "one-minus-dst-alpha",
}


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
        return _enum_to_wgpu(_BLEND_OP_MAP, self)


_BLEND_OP_MAP: dict[GPUBlendOp, str] = {
    GPUBlendOp.ADD: "add",
    GPUBlendOp.SUBTRACT: "subtract",
    GPUBlendOp.REVERSE_SUBTRACT: "reverse-subtract",
    GPUBlendOp.MIN: "min",
    GPUBlendOp.MAX: "max",
}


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
        return _enum_to_wgpu(_VERTEX_ELEMENT_FORMAT_MAP, self)


_VERTEX_ELEMENT_FORMAT_MAP: dict[GPUVertexElementFormat, str] = {
    GPUVertexElementFormat.FLOAT: "float32",
    GPUVertexElementFormat.FLOAT2: "float32x2",
    GPUVertexElementFormat.FLOAT3: "float32x3",
    GPUVertexElementFormat.FLOAT4: "float32x4",
    GPUVertexElementFormat.UBYTE4_NORM: "unorm8x4",
}


class GPUVertexInputRate(Enum):
    """정점 버퍼 데이터가 갱신되는 주기를 정의합니다."""

    VERTEX = auto()
    """정점마다 다음 데이터를 읽음을 의미합니다."""

    INSTANCE = auto()
    """인스턴스마다 다음 데이터를 읽음을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_VERTEX_INPUT_RATE_MAP, self)


_VERTEX_INPUT_RATE_MAP: dict[GPUVertexInputRate, str] = {
    GPUVertexInputRate.VERTEX: "vertex",
    GPUVertexInputRate.INSTANCE: "instance",
}


class GPUIndexElementSize(Enum):
    """인덱스 버퍼 원소의 비트 크기를 정의합니다."""

    UINT16 = auto()
    """16비트 부호 없는 정수 인덱스를 의미합니다."""

    UINT32 = auto()
    """32비트 부호 없는 정수 인덱스를 의미합니다."""

    @property
    def byte_size(self) -> int:
        """인덱스 하나가 차지하는 바이트 크기를 반환합니다."""
        return 2 if self is GPUIndexElementSize.UINT16 else 4

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_INDEX_ELEMENT_SIZE_MAP, self)


_INDEX_ELEMENT_SIZE_MAP: dict[GPUIndexElementSize, str] = {
    GPUIndexElementSize.UINT16: "uint16",
    GPUIndexElementSize.UINT32: "uint32",
}


class GPUFilter(Enum):
    """텍스처 샘플링 필터링 방식을 정의합니다."""

    NEAREST = auto()
    """가장 가까운 텍셀을 선택함을 의미합니다."""

    LINEAR = auto()
    """주변 텍셀을 선형 보간함을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_FILTER_MAP, self)


_FILTER_MAP: dict[GPUFilter, str] = {
    GPUFilter.NEAREST: "nearest",
    GPUFilter.LINEAR: "linear",
}


class GPUSamplerMipmapMode(Enum):
    """밉맵 레벨 선택 필터링 방식을 정의합니다."""

    NEAREST = auto()
    """가장 가까운 밉맵 레벨을 선택함을 의미합니다."""

    LINEAR = auto()
    """인접한 두 밉맵 레벨을 선형 보간함을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_SAMPLER_MIPMAP_MODE_MAP, self)


_SAMPLER_MIPMAP_MODE_MAP: dict[GPUSamplerMipmapMode, str] = {
    GPUSamplerMipmapMode.NEAREST: "nearest",
    GPUSamplerMipmapMode.LINEAR: "linear",
}


class GPUSamplerAddressMode(Enum):
    """UV 범위를 벗어난 텍스처 좌표 처리 방식을 정의합니다."""

    REPEAT = auto()
    """텍스처를 반복함을 의미합니다."""

    MIRRORED_REPEAT = auto()
    """텍스처를 뒤집어 반복함을 의미합니다."""

    CLAMP_TO_EDGE = auto()
    """가장자리 텍셀 색상으로 고정함을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_SAMPLER_ADDRESS_MODE_MAP, self)


_SAMPLER_ADDRESS_MODE_MAP: dict[GPUSamplerAddressMode, str] = {
    GPUSamplerAddressMode.REPEAT: "repeat",
    GPUSamplerAddressMode.MIRRORED_REPEAT: "mirror-repeat",
    GPUSamplerAddressMode.CLAMP_TO_EDGE: "clamp-to-edge",
}


class GPULoadOp(Enum):
    """렌더 패스 시작 시 타깃 내용을 처리하는 방식을 정의합니다."""

    LOAD = auto()
    """기존 타깃 내용을 유지함을 의미합니다."""

    CLEAR = auto()
    """지정한 초기값으로 타깃을 채움을 의미합니다."""

    DONT_CARE = auto()
    """기존 타깃 내용을 보존하지 않음을 의미합니다."""

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_LOAD_OP_MAP, self)


# wgpu에는 DONT_CARE가 없으므로 기존 내용을 읽어 오지 않는 clear로 대응합니다.
_LOAD_OP_MAP: dict[GPULoadOp, str] = {
    GPULoadOp.LOAD: "load",
    GPULoadOp.CLEAR: "clear",
    GPULoadOp.DONT_CARE: "clear",
}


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
        return _enum_to_wgpu(_STORE_OP_MAP, self)


# wgpu의 멀티샘플 해소는 저장 방식이 아니라 별도 해소 타깃으로 지정하므로 RESOLVE 계열은 대응 값이 없습니다.
_STORE_OP_MAP: dict[GPUStoreOp, str] = {
    GPUStoreOp.STORE: "store",
    GPUStoreOp.DONT_CARE: "discard",
}


@dataclass(frozen=True, slots=True)
class GPUColor:
    """정규화된 RGBA 부동소수점 색상을 정의합니다."""

    r: float = 0.0
    """적색 성분."""

    g: float = 0.0
    """녹색 성분."""

    b: float = 0.0
    """청색 성분."""

    a: float = 1.0
    """알파 성분."""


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
