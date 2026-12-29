"""GPU 파이프라인·패스·샘플러에서 공유하는 열거형과 값 타입을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from typing import Final

from .._dependencies import SDL


def _enum_from_sdl[TEnum: Enum](
    enum_type: type[TEnum],
    mapping: tuple[tuple[TEnum, str], ...],
    value: int,
    label: str,
) -> TEnum:
    for member, symbol in mapping:
        if value == int(getattr(SDL, symbol)):
            return member

    raise ValueError(f"지원하지 않는 SDL3 {label} 값입니다: {value}")


def _enum_to_sdl[TEnum: Enum](mapping: tuple[tuple[TEnum, str], ...], member: TEnum) -> int:
    for candidate, symbol in mapping:
        if candidate is member:
            return int(getattr(SDL, symbol))

    raise ValueError(f"매핑되지 않은 열거형 값입니다: {member}")


def _enum_to_wgpu[TEnum: Enum](mapping: dict[TEnum, str], member: TEnum) -> str:
    value: str | None = mapping.get(member)
    if value is None:
        raise ValueError(f"wgpu에서 지원하지 않는 열거형 값입니다: {member}")

    return value


class GPUShaderFormat(IntFlag):
    """GPU 장치가 지원하는 셰이더 바이트코드 형식을 정의합니다."""

    INVALID = 0
    """유효하지 않은 셰이더 형식을 의미합니다."""

    PRIVATE = 1 << 0
    """백엔드 전용 비공개 셰이더 형식을 의미합니다."""

    SPIRV = 1 << 1
    """Vulkan용 SPIR-V 바이트코드를 의미합니다."""

    DXBC = 1 << 2
    """Direct3D 11/12용 DXBC 바이트코드를 의미합니다."""

    DXIL = 1 << 3
    """Direct3D 12용 DXIL 바이트코드를 의미합니다."""

    MSL = 1 << 4
    """Metal 셰이딩 언어 소스를 의미합니다."""

    METALLIB = 1 << 5
    """사전 컴파일된 Metal 라이브러리를 의미합니다."""

    @classmethod
    def _from_sdl(cls, mask: int) -> GPUShaderFormat:
        result: GPUShaderFormat = cls.INVALID
        for flag, symbol in _SHADER_FORMAT_MAP:
            if mask & int(getattr(SDL, symbol)):
                result |= flag

        return result

    def _to_sdl(self) -> int:
        result: int = 0
        for flag, symbol in _SHADER_FORMAT_MAP:
            if self & flag:
                result |= int(getattr(SDL, symbol))

        return result


_SHADER_FORMAT_MAP: tuple[tuple[GPUShaderFormat, str], ...] = (
    (GPUShaderFormat.PRIVATE, "GPU_SHADERFORMAT_PRIVATE"),
    (GPUShaderFormat.SPIRV, "GPU_SHADERFORMAT_SPIRV"),
    (GPUShaderFormat.DXBC, "GPU_SHADERFORMAT_DXBC"),
    (GPUShaderFormat.DXIL, "GPU_SHADERFORMAT_DXIL"),
    (GPUShaderFormat.MSL, "GPU_SHADERFORMAT_MSL"),
    (GPUShaderFormat.METALLIB, "GPU_SHADERFORMAT_METALLIB"),
)

DEFAULT_SHADER_FORMATS: Final[GPUShaderFormat] = GPUShaderFormat.SPIRV | GPUShaderFormat.DXIL | GPUShaderFormat.MSL
"""플랫폼 기본 셰이더 형식 조합."""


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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUTextureFormat:
        return _enum_from_sdl(cls, _TEXTURE_FORMAT_MAP, value, "텍스처 형식")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_TEXTURE_FORMAT_MAP, self)

    @classmethod
    def _from_wgpu(cls, value: str) -> GPUTextureFormat:
        for member, name in _WGPU_TEXTURE_FORMATS.items():
            if name == value:
                return member

        raise ValueError(f"지원하지 않는 wgpu 텍스처 형식입니다: {value}")

    def _to_wgpu(self) -> str:
        return _enum_to_wgpu(_WGPU_TEXTURE_FORMATS, self)


_TEXTURE_FORMAT_MAP: tuple[tuple[GPUTextureFormat, str], ...] = (
    (GPUTextureFormat.INVALID, "GPU_TEXTUREFORMAT_INVALID"),
    (GPUTextureFormat.R8G8B8A8_UNORM, "GPU_TEXTUREFORMAT_R8G8B8A8_UNORM"),
    (GPUTextureFormat.B8G8R8A8_UNORM, "GPU_TEXTUREFORMAT_B8G8R8A8_UNORM"),
    (GPUTextureFormat.R8G8B8A8_UNORM_SRGB, "GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB"),
    (GPUTextureFormat.B8G8R8A8_UNORM_SRGB, "GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB"),
    (GPUTextureFormat.D16_UNORM, "GPU_TEXTUREFORMAT_D16_UNORM"),
    (GPUTextureFormat.D24_UNORM, "GPU_TEXTUREFORMAT_D24_UNORM"),
    (GPUTextureFormat.D32_FLOAT, "GPU_TEXTUREFORMAT_D32_FLOAT"),
    (GPUTextureFormat.D24_UNORM_S8_UINT, "GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT"),
    (GPUTextureFormat.D32_FLOAT_S8_UINT, "GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT"),
)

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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUPrimitiveTopology:
        return _enum_from_sdl(cls, _PRIMITIVE_TOPOLOGY_MAP, value, "프리미티브 토폴로지")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_PRIMITIVE_TOPOLOGY_MAP, self)


_PRIMITIVE_TOPOLOGY_MAP: tuple[tuple[GPUPrimitiveTopology, str], ...] = (
    (GPUPrimitiveTopology.TRIANGLE_LIST, "GPU_PRIMITIVETYPE_TRIANGLELIST"),
    (GPUPrimitiveTopology.TRIANGLE_STRIP, "GPU_PRIMITIVETYPE_TRIANGLESTRIP"),
    (GPUPrimitiveTopology.LINE_LIST, "GPU_PRIMITIVETYPE_LINELIST"),
    (GPUPrimitiveTopology.LINE_STRIP, "GPU_PRIMITIVETYPE_LINESTRIP"),
    (GPUPrimitiveTopology.POINT_LIST, "GPU_PRIMITIVETYPE_POINTLIST"),
)


class GPUFillMode(Enum):
    """삼각형 래스터화 채움 방식을 정의합니다."""

    FILL = auto()
    """삼각형 내부를 채워 그림을 의미합니다."""

    LINE = auto()
    """삼각형 외곽선을 와이어프레임으로 그림을 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUFillMode:
        return _enum_from_sdl(cls, _FILL_MODE_MAP, value, "채움 모드")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_FILL_MODE_MAP, self)


_FILL_MODE_MAP: tuple[tuple[GPUFillMode, str], ...] = (
    (GPUFillMode.FILL, "GPU_FILLMODE_FILL"),
    (GPUFillMode.LINE, "GPU_FILLMODE_LINE"),
)


class GPUCullMode(Enum):
    """삼각형 면 제거 기준을 정의합니다."""

    NONE = auto()
    """앞면과 뒷면을 모두 그림을 의미합니다."""

    FRONT = auto()
    """앞면을 제거함을 의미합니다."""

    BACK = auto()
    """뒷면을 제거함을 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUCullMode:
        return _enum_from_sdl(cls, _CULL_MODE_MAP, value, "컬링 모드")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_CULL_MODE_MAP, self)


_CULL_MODE_MAP: tuple[tuple[GPUCullMode, str], ...] = (
    (GPUCullMode.NONE, "GPU_CULLMODE_NONE"),
    (GPUCullMode.FRONT, "GPU_CULLMODE_FRONT"),
    (GPUCullMode.BACK, "GPU_CULLMODE_BACK"),
)


class GPUFrontFace(Enum):
    """삼각형 앞면의 정점 감기 방향을 정의합니다."""

    COUNTER_CLOCKWISE = auto()
    """반시계 방향을 앞면으로 간주함을 의미합니다."""

    CLOCKWISE = auto()
    """시계 방향을 앞면으로 간주함을 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUFrontFace:
        return _enum_from_sdl(cls, _FRONT_FACE_MAP, value, "앞면 감기 방향")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_FRONT_FACE_MAP, self)


_FRONT_FACE_MAP: tuple[tuple[GPUFrontFace, str], ...] = (
    (GPUFrontFace.COUNTER_CLOCKWISE, "GPU_FRONTFACE_COUNTER_CLOCKWISE"),
    (GPUFrontFace.CLOCKWISE, "GPU_FRONTFACE_CLOCKWISE"),
)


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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUCompareOp:
        return _enum_from_sdl(cls, _COMPARE_OP_MAP, value, "비교 연산")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_COMPARE_OP_MAP, self)


_COMPARE_OP_MAP: tuple[tuple[GPUCompareOp, str], ...] = (
    (GPUCompareOp.INVALID, "GPU_COMPAREOP_INVALID"),
    (GPUCompareOp.NEVER, "GPU_COMPAREOP_NEVER"),
    (GPUCompareOp.LESS, "GPU_COMPAREOP_LESS"),
    (GPUCompareOp.EQUAL, "GPU_COMPAREOP_EQUAL"),
    (GPUCompareOp.LESS_OR_EQUAL, "GPU_COMPAREOP_LESS_OR_EQUAL"),
    (GPUCompareOp.GREATER, "GPU_COMPAREOP_GREATER"),
    (GPUCompareOp.NOT_EQUAL, "GPU_COMPAREOP_NOT_EQUAL"),
    (GPUCompareOp.GREATER_OR_EQUAL, "GPU_COMPAREOP_GREATER_OR_EQUAL"),
    (GPUCompareOp.ALWAYS, "GPU_COMPAREOP_ALWAYS"),
)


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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUBlendFactor:
        return _enum_from_sdl(cls, _BLEND_FACTOR_MAP, value, "블렌드 계수")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_BLEND_FACTOR_MAP, self)


_BLEND_FACTOR_MAP: tuple[tuple[GPUBlendFactor, str], ...] = (
    (GPUBlendFactor.ZERO, "GPU_BLENDFACTOR_ZERO"),
    (GPUBlendFactor.ONE, "GPU_BLENDFACTOR_ONE"),
    (GPUBlendFactor.SRC_COLOR, "GPU_BLENDFACTOR_SRC_COLOR"),
    (GPUBlendFactor.ONE_MINUS_SRC_COLOR, "GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR"),
    (GPUBlendFactor.DST_COLOR, "GPU_BLENDFACTOR_DST_COLOR"),
    (GPUBlendFactor.ONE_MINUS_DST_COLOR, "GPU_BLENDFACTOR_ONE_MINUS_DST_COLOR"),
    (GPUBlendFactor.SRC_ALPHA, "GPU_BLENDFACTOR_SRC_ALPHA"),
    (GPUBlendFactor.ONE_MINUS_SRC_ALPHA, "GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA"),
    (GPUBlendFactor.DST_ALPHA, "GPU_BLENDFACTOR_DST_ALPHA"),
    (GPUBlendFactor.ONE_MINUS_DST_ALPHA, "GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA"),
)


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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUBlendOp:
        return _enum_from_sdl(cls, _BLEND_OP_MAP, value, "블렌드 연산")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_BLEND_OP_MAP, self)


_BLEND_OP_MAP: tuple[tuple[GPUBlendOp, str], ...] = (
    (GPUBlendOp.ADD, "GPU_BLENDOP_ADD"),
    (GPUBlendOp.SUBTRACT, "GPU_BLENDOP_SUBTRACT"),
    (GPUBlendOp.REVERSE_SUBTRACT, "GPU_BLENDOP_REVERSE_SUBTRACT"),
    (GPUBlendOp.MIN, "GPU_BLENDOP_MIN"),
    (GPUBlendOp.MAX, "GPU_BLENDOP_MAX"),
)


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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUVertexElementFormat:
        return _enum_from_sdl(cls, _VERTEX_ELEMENT_FORMAT_MAP, value, "정점 속성 형식")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_VERTEX_ELEMENT_FORMAT_MAP, self)


_VERTEX_ELEMENT_FORMAT_MAP: tuple[tuple[GPUVertexElementFormat, str], ...] = (
    (GPUVertexElementFormat.FLOAT, "GPU_VERTEXELEMENTFORMAT_FLOAT"),
    (GPUVertexElementFormat.FLOAT2, "GPU_VERTEXELEMENTFORMAT_FLOAT2"),
    (GPUVertexElementFormat.FLOAT3, "GPU_VERTEXELEMENTFORMAT_FLOAT3"),
    (GPUVertexElementFormat.FLOAT4, "GPU_VERTEXELEMENTFORMAT_FLOAT4"),
    (GPUVertexElementFormat.UBYTE4_NORM, "GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM"),
)


class GPUVertexInputRate(Enum):
    """정점 버퍼 데이터가 갱신되는 주기를 정의합니다."""

    VERTEX = auto()
    """정점마다 다음 데이터를 읽음을 의미합니다."""

    INSTANCE = auto()
    """인스턴스마다 다음 데이터를 읽음을 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUVertexInputRate:
        return _enum_from_sdl(cls, _VERTEX_INPUT_RATE_MAP, value, "정점 입력 주기")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_VERTEX_INPUT_RATE_MAP, self)


_VERTEX_INPUT_RATE_MAP: tuple[tuple[GPUVertexInputRate, str], ...] = (
    (GPUVertexInputRate.VERTEX, "GPU_VERTEXINPUTRATE_VERTEX"),
    (GPUVertexInputRate.INSTANCE, "GPU_VERTEXINPUTRATE_INSTANCE"),
)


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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUIndexElementSize:
        return _enum_from_sdl(cls, _INDEX_ELEMENT_SIZE_MAP, value, "인덱스 원소 크기")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_INDEX_ELEMENT_SIZE_MAP, self)


_INDEX_ELEMENT_SIZE_MAP: tuple[tuple[GPUIndexElementSize, str], ...] = (
    (GPUIndexElementSize.UINT16, "GPU_INDEXELEMENTSIZE_16BIT"),
    (GPUIndexElementSize.UINT32, "GPU_INDEXELEMENTSIZE_32BIT"),
)


class GPUFilter(Enum):
    """텍스처 샘플링 필터링 방식을 정의합니다."""

    NEAREST = auto()
    """가장 가까운 텍셀을 선택함을 의미합니다."""

    LINEAR = auto()
    """주변 텍셀을 선형 보간함을 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUFilter:
        return _enum_from_sdl(cls, _FILTER_MAP, value, "필터링 모드")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_FILTER_MAP, self)


_FILTER_MAP: tuple[tuple[GPUFilter, str], ...] = (
    (GPUFilter.NEAREST, "GPU_FILTER_NEAREST"),
    (GPUFilter.LINEAR, "GPU_FILTER_LINEAR"),
)


class GPUSamplerMipmapMode(Enum):
    """밉맵 레벨 선택 필터링 방식을 정의합니다."""

    NEAREST = auto()
    """가장 가까운 밉맵 레벨을 선택함을 의미합니다."""

    LINEAR = auto()
    """인접한 두 밉맵 레벨을 선형 보간함을 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUSamplerMipmapMode:
        return _enum_from_sdl(cls, _SAMPLER_MIPMAP_MODE_MAP, value, "밉맵 모드")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_SAMPLER_MIPMAP_MODE_MAP, self)


_SAMPLER_MIPMAP_MODE_MAP: tuple[tuple[GPUSamplerMipmapMode, str], ...] = (
    (GPUSamplerMipmapMode.NEAREST, "GPU_SAMPLERMIPMAPMODE_NEAREST"),
    (GPUSamplerMipmapMode.LINEAR, "GPU_SAMPLERMIPMAPMODE_LINEAR"),
)


class GPUSamplerAddressMode(Enum):
    """UV 범위를 벗어난 텍스처 좌표 처리 방식을 정의합니다."""

    REPEAT = auto()
    """텍스처를 반복함을 의미합니다."""

    MIRRORED_REPEAT = auto()
    """텍스처를 뒤집어 반복함을 의미합니다."""

    CLAMP_TO_EDGE = auto()
    """가장자리 텍셀 색상으로 고정함을 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUSamplerAddressMode:
        return _enum_from_sdl(cls, _SAMPLER_ADDRESS_MODE_MAP, value, "샘플러 주소 모드")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_SAMPLER_ADDRESS_MODE_MAP, self)


_SAMPLER_ADDRESS_MODE_MAP: tuple[tuple[GPUSamplerAddressMode, str], ...] = (
    (GPUSamplerAddressMode.REPEAT, "GPU_SAMPLERADDRESSMODE_REPEAT"),
    (GPUSamplerAddressMode.MIRRORED_REPEAT, "GPU_SAMPLERADDRESSMODE_MIRRORED_REPEAT"),
    (GPUSamplerAddressMode.CLAMP_TO_EDGE, "GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE"),
)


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
