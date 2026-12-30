"""GPU 텍스처 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from typing import TYPE_CHECKING, ClassVar, override

import wgpu

from .gpu_resource import GPUResource

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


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
        match value:
            case "rgba8unorm":
                return cls.R8G8B8A8_UNORM
            case "bgra8unorm":
                return cls.B8G8R8A8_UNORM
            case "rgba8unorm-srgb":
                return cls.R8G8B8A8_UNORM_SRGB
            case "bgra8unorm-srgb":
                return cls.B8G8R8A8_UNORM_SRGB
            case "depth16unorm":
                return cls.D16_UNORM
            case "depth24plus":
                return cls.D24_UNORM
            case "depth32float":
                return cls.D32_FLOAT
            case "depth24plus-stencil8":
                return cls.D24_UNORM_S8_UINT
            case "depth32float-stencil8":
                return cls.D32_FLOAT_S8_UINT
            case _:
                raise ValueError(f"지원하지 않는 wgpu 텍스처 형식입니다: {value}")

    def _to_wgpu(self) -> str:
        match self:
            case GPUTextureFormat.R8G8B8A8_UNORM:
                return "rgba8unorm"
            case GPUTextureFormat.B8G8R8A8_UNORM:
                return "bgra8unorm"
            case GPUTextureFormat.R8G8B8A8_UNORM_SRGB:
                return "rgba8unorm-srgb"
            case GPUTextureFormat.B8G8R8A8_UNORM_SRGB:
                return "bgra8unorm-srgb"
            case GPUTextureFormat.D16_UNORM:
                return "depth16unorm"
            case GPUTextureFormat.D24_UNORM:
                return "depth24plus"
            case GPUTextureFormat.D32_FLOAT:
                return "depth32float"
            case GPUTextureFormat.D24_UNORM_S8_UINT:
                return "depth24plus-stencil8"
            case GPUTextureFormat.D32_FLOAT_S8_UINT:
                return "depth32float-stencil8"
            case _:
                raise ValueError(f"wgpu에서 지원하지 않는 열거형 값입니다: {self}")


# 내부 메모리 배치가 정해지지 않은 24비트 깊이와 스텐실 혼합 형식은 wgpu에서 버퍼로 복사할 수 없습니다.
_TRANSFER_PIXEL_SIZES: dict[GPUTextureFormat, int] = {
    GPUTextureFormat.R8G8B8A8_UNORM: 4,
    GPUTextureFormat.B8G8R8A8_UNORM: 4,
    GPUTextureFormat.R8G8B8A8_UNORM_SRGB: 4,
    GPUTextureFormat.B8G8R8A8_UNORM_SRGB: 4,
    GPUTextureFormat.D16_UNORM: 2,
    GPUTextureFormat.D32_FLOAT: 4,
}


class GPUTextureType(Enum):
    """GPU 텍스처의 차원 유형을 정의합니다."""

    TEXTURE_2D = auto()
    """2차원 텍스처를 의미합니다."""

    TEXTURE_2D_ARRAY = auto()
    """2차원 텍스처 배열을 의미합니다."""

    TEXTURE_3D = auto()
    """3차원 볼륨 텍스처를 의미합니다."""

    CUBE = auto()
    """6면 큐브맵 텍스처를 의미합니다."""

    CUBE_ARRAY = auto()
    """큐브맵 텍스처 배열을 의미합니다."""

    def _to_wgpu(self) -> str:
        # wgpu에서 배열과 큐브맵은 2차원 텍스처이며 해석 방식은 뷰를 만들 때 지정합니다.
        return "3d" if self is GPUTextureType.TEXTURE_3D else "2d"


class GPUTextureUsage(IntFlag):
    """GPU 텍스처의 사용 용도 플래그를 정의합니다."""

    SAMPLER = 1 << 0
    """셰이더 샘플링 용도를 의미합니다."""

    COLOR_TARGET = 1 << 1
    """렌더 패스 컬러 타깃 용도를 의미합니다."""

    DEPTH_STENCIL_TARGET = 1 << 2
    """렌더 패스 깊이·스텐실 타깃 용도를 의미합니다."""

    GRAPHICS_STORAGE_READ = 1 << 3
    """그래픽스 셰이더 읽기 전용 저장 텍스처 용도를 의미합니다."""

    COMPUTE_STORAGE_READ = 1 << 4
    """컴퓨트 셰이더 읽기 전용 저장 텍스처 용도를 의미합니다."""

    COMPUTE_STORAGE_WRITE = 1 << 5
    """컴퓨트 셰이더 읽기/쓰기 저장 텍스처 용도를 의미합니다."""

    def _to_wgpu(self) -> int:
        # 복사 용도를 따로 선언하지 않는 공개 API에서도 복사 패스를 쓸 수 있도록 항상 허용합니다.
        result: int = wgpu.TextureUsage.COPY_SRC | wgpu.TextureUsage.COPY_DST
        if self & GPUTextureUsage.SAMPLER:
            result |= wgpu.TextureUsage.TEXTURE_BINDING
        if self & (GPUTextureUsage.COLOR_TARGET | GPUTextureUsage.DEPTH_STENCIL_TARGET):
            result |= wgpu.TextureUsage.RENDER_ATTACHMENT

        storage: GPUTextureUsage = (
            GPUTextureUsage.GRAPHICS_STORAGE_READ
            | GPUTextureUsage.COMPUTE_STORAGE_READ
            | GPUTextureUsage.COMPUTE_STORAGE_WRITE
        )
        if self & storage:
            result |= wgpu.TextureUsage.STORAGE_BINDING

        return result


@dataclass(frozen=True, slots=True)
class GPUTextureOptions:
    """GPU 텍스처 생성 옵션을 정의합니다."""

    width: int
    """텍스처 픽셀 너비."""

    height: int
    """텍스처 픽셀 높이."""

    texture_format: GPUTextureFormat
    """텍스처 픽셀 형식."""

    usage: GPUTextureUsage
    """텍스처 사용 용도 플래그."""

    texture_type: GPUTextureType = GPUTextureType.TEXTURE_2D
    """텍스처 차원 유형."""

    layer_count_or_depth: int = 1
    """2D 배열·큐브맵은 레이어 수, 3D는 깊이 픽셀 수."""

    num_levels: int = 1
    """생성할 밉맵 레벨 수."""


class GPUTexture(GPUResource):
    """GPU 장치에 생성된 텍스처의 수명과 메타데이터를 관리합니다."""

    _VIEW_DIMENSIONS: ClassVar[dict[GPUTextureType, str]] = {
        GPUTextureType.TEXTURE_2D: "2d",
        GPUTextureType.TEXTURE_2D_ARRAY: "2d-array",
        GPUTextureType.TEXTURE_3D: "3d",
        GPUTextureType.CUBE: "cube",
        GPUTextureType.CUBE_ARRAY: "cube-array",
    }

    _DEPTH_VIEW_FORMATS: ClassVar[dict[GPUTextureFormat, GPUTextureFormat]] = {
        GPUTextureFormat.D24_UNORM_S8_UINT: GPUTextureFormat.D24_UNORM,
        GPUTextureFormat.D32_FLOAT_S8_UINT: GPUTextureFormat.D32_FLOAT,
    }

    def __init__(self, handle: wgpu.GPUTexture, options: GPUTextureOptions) -> None:
        """생성된 네이티브 텍스처 핸들을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 텍스처
            options: 유형·크기·픽셀 형식·용도·밉맵·레이어/깊이 옵션
        """
        self._handle: wgpu.GPUTexture | None = handle
        self._sampled_view: wgpu.GPUTextureView | None = None
        self._options: GPUTextureOptions = options

    @property
    def width(self) -> int:
        """텍스처의 픽셀 너비를 반환합니다."""
        return self._options.width

    @property
    def height(self) -> int:
        """텍스처의 픽셀 높이를 반환합니다."""
        return self._options.height

    @property
    def size(self) -> tuple[int, int]:
        """텍스처의 (너비, 높이) 픽셀 크기를 반환합니다."""
        return self._options.width, self._options.height

    @property
    def texture_format(self) -> GPUTextureFormat:
        """텍스처의 픽셀 형식을 반환합니다."""
        return self._options.texture_format

    @property
    def usage(self) -> GPUTextureUsage:
        """텍스처에 지정된 사용 용도 플래그를 반환합니다."""
        return self._options.usage

    @property
    def texture_type(self) -> GPUTextureType:
        """텍스처의 차원 유형을 반환합니다."""
        return self._options.texture_type

    @property
    def layer_count_or_depth(self) -> int:
        """텍스처의 레이어 수 또는 깊이 픽셀 수를 반환합니다."""
        return self._options.layer_count_or_depth

    @property
    def depth(self) -> int:
        """3차원 텍스처의 깊이 픽셀 수를 반환하며 그 외 유형은 1을 반환합니다."""
        if self._options.texture_type is GPUTextureType.TEXTURE_3D:
            return self._options.layer_count_or_depth

        return 1

    @property
    def num_levels(self) -> int:
        """텍스처의 밉맵 레벨 수를 반환합니다."""
        return self._options.num_levels

    @property
    def layer_count(self) -> int:
        """텍스처의 배열 레이어 수를 반환하며 3차원 텍스처는 1을 반환합니다."""
        if self._options.texture_type is GPUTextureType.TEXTURE_3D:
            return 1

        return self._options.layer_count_or_depth

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 텍스처 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 GPU 텍스처 핸들을 해제합니다.

        Args:
            device: 해당 텍스처를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 텍스처를 참조하는 렌더·복사 패스와 GPU 작업이 끝난 뒤 호출해야 합니다.
        """
        handle: wgpu.GPUTexture | None = self._handle
        if handle is None:
            return

        handle.destroy()
        self._handle = None
        self._sampled_view = None

    @property
    def _native_texture(self) -> wgpu.GPUTexture:
        if self._handle is None:
            raise RuntimeError("GPU 텍스처가 이미 해제되었습니다.")

        return self._handle

    @property
    def _native_sampled_view(self) -> wgpu.GPUTextureView:
        texture: wgpu.GPUTexture = self._native_texture
        if self._sampled_view is None:
            texture_format: GPUTextureFormat = self._options.texture_format
            # 셰이더는 깊이와 스텐실을 한 뷰로 함께 읽을 수 없으므로 깊이만 노출합니다.
            view_format: GPUTextureFormat = self._DEPTH_VIEW_FORMATS.get(texture_format, texture_format)
            try:
                self._sampled_view = texture.create_view(
                    format=view_format._to_wgpu(),
                    dimension=self._VIEW_DIMENSIONS[self._options.texture_type],
                    aspect="depth-only" if texture_format.has_stencil else "all",
                )
            except wgpu.GPUError as error:
                raise RuntimeError(f"GPU 텍스처 뷰 생성에 실패했습니다. {error}") from error

        return self._sampled_view
