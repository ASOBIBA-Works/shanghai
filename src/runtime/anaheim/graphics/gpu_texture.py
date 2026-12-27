"""SDL3 GPU 2차원 텍스처 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_resource import GPUResource
from .gpu_types import GPUTextureFormat

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


class GPUTextureType(Enum):
    """GPU 텍스처의 차원 유형을 정의합니다."""

    TEXTURE_2D = auto()
    """2차원 텍스처를 의미합니다."""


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


@dataclass(frozen=True, slots=True)
class GPUTexture2DCreateInfo:
    """2차원 GPU 텍스처 생성 정보를 정의합니다."""

    width: int
    """텍스처 픽셀 너비."""

    height: int
    """텍스처 픽셀 높이."""

    texture_format: GPUTextureFormat
    """텍스처 픽셀 형식."""

    usage: GPUTextureUsage
    """텍스처 사용 용도 플래그."""

    num_levels: int = 1
    """생성할 밉맵 레벨 수."""

    layer_count: int = 1
    """텍스처 배열 레이어 수."""


class GPUTexture2D(GPUResource):
    """GPU 장치에 생성된 2차원 텍스처의 수명과 크기 정보를 관리합니다."""

    def __init__(
        self,
        device: GPUDevice,
        handle: SDL.GPUTexture,
        width: int,
        height: int,
        texture_format: GPUTextureFormat,
        usage: GPUTextureUsage,
        *,
        num_levels: int = 1,
        layer_count: int = 1,
    ) -> None:
        """생성된 2차원 네이티브 텍스처 핸들을 감싸 초기화합니다.

        Args:
            device: 해당 텍스처를 소유하는 GPU 장치
            handle: SDL3 GPU 텍스처 네이티브 핸들
            width: 텍스처의 픽셀 너비
            height: 텍스처의 픽셀 높이
            texture_format: 텍스처의 픽셀 형식
            usage: 텍스처에 허용된 사용 용도 플래그
            num_levels: 생성된 밉맵 레벨 수
            layer_count: 텍스처 배열의 레이어 수
        """
        super().__init__(device)
        self._handle: SDL.GPUTexture | None = handle
        self._width: int = width
        self._height: int = height
        self._format: GPUTextureFormat = texture_format
        self._usage: GPUTextureUsage = usage
        self._num_levels: int = num_levels
        self._layer_count: int = layer_count

    @property
    def width(self) -> int:
        """텍스처의 픽셀 너비를 반환합니다."""
        return self._width

    @property
    def height(self) -> int:
        """텍스처의 픽셀 높이를 반환합니다."""
        return self._height

    @property
    def size(self) -> tuple[int, int]:
        """텍스처의 (너비, 높이) 픽셀 크기를 반환합니다."""
        return self._width, self._height

    @property
    def texture_format(self) -> GPUTextureFormat:
        """텍스처의 픽셀 형식을 반환합니다."""
        return self._format

    @property
    def usage(self) -> GPUTextureUsage:
        """텍스처에 지정된 사용 용도 플래그를 반환합니다."""
        return self._usage

    @property
    def num_levels(self) -> int:
        """텍스처의 밉맵 레벨 수를 반환합니다."""
        return self._num_levels

    @property
    def layer_count(self) -> int:
        """텍스처의 레이어 수를 반환합니다."""
        return self._layer_count

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 텍스처 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def close(self) -> None:
        """네이티브 GPU 텍스처 핸들을 해제합니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 텍스처를 참조하는 렌더·복사 패스와 GPU 작업이 끝난 뒤 호출해야 합니다.
        """
        handle: SDL.GPUTexture | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUTexture(self._device._require_open(), handle)
        self._handle = None

    def _require_open(self) -> SDL.GPUTexture:
        if self._handle is None:
            raise RuntimeError("GPU 텍스처가 이미 해제되었습니다.")

        return self._handle


def _to_sdl_texture_type(texture_type: GPUTextureType) -> int:
    return int(SDL.GPU_TEXTURETYPE_2D)


def _to_sdl_texture_usage(usage: GPUTextureUsage) -> int:
    result: int = 0
    mapping: tuple[tuple[GPUTextureUsage, str], ...] = (
        (GPUTextureUsage.SAMPLER, "GPU_TEXTUREUSAGE_SAMPLER"),
        (GPUTextureUsage.COLOR_TARGET, "GPU_TEXTUREUSAGE_COLOR_TARGET"),
        (GPUTextureUsage.DEPTH_STENCIL_TARGET, "GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET"),
        (GPUTextureUsage.GRAPHICS_STORAGE_READ, "GPU_TEXTUREUSAGE_GRAPHICS_STORAGE_READ"),
        (GPUTextureUsage.COMPUTE_STORAGE_READ, "GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ"),
        (GPUTextureUsage.COMPUTE_STORAGE_WRITE, "GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE"),
    )
    for flag, symbol in mapping:
        if usage & flag:
            result |= int(getattr(SDL, symbol))

    return result
