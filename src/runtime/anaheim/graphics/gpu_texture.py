"""GPU 텍스처 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from typing import TYPE_CHECKING, override

import wgpu

from .._dependencies import SDL
from .gpu_resource import GPUResource
from .gpu_types import GPUTextureFormat, _enum_from_sdl, _enum_to_sdl

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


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

    @classmethod
    def _from_sdl(cls, value: int) -> GPUTextureType:
        return _enum_from_sdl(cls, _TEXTURE_TYPE_MAP, value, "텍스처 유형")

    def _to_sdl(self) -> int:
        return _enum_to_sdl(_TEXTURE_TYPE_MAP, self)

    def _to_wgpu(self) -> str:
        # wgpu에서 배열과 큐브맵은 2차원 텍스처이며 해석 방식은 뷰를 만들 때 지정합니다.
        return "3d" if self is GPUTextureType.TEXTURE_3D else "2d"


_TEXTURE_TYPE_MAP: tuple[tuple[GPUTextureType, str], ...] = (
    (GPUTextureType.TEXTURE_2D, "GPU_TEXTURETYPE_2D"),
    (GPUTextureType.TEXTURE_2D_ARRAY, "GPU_TEXTURETYPE_2D_ARRAY"),
    (GPUTextureType.TEXTURE_3D, "GPU_TEXTURETYPE_3D"),
    (GPUTextureType.CUBE, "GPU_TEXTURETYPE_CUBE"),
    (GPUTextureType.CUBE_ARRAY, "GPU_TEXTURETYPE_CUBE_ARRAY"),
)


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

    @classmethod
    def _from_sdl(cls, mask: int) -> GPUTextureUsage:
        result: GPUTextureUsage = cls(0)
        mapping: tuple[tuple[str, GPUTextureUsage], ...] = (
            ("GPU_TEXTUREUSAGE_SAMPLER", cls.SAMPLER),
            ("GPU_TEXTUREUSAGE_COLOR_TARGET", cls.COLOR_TARGET),
            ("GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET", cls.DEPTH_STENCIL_TARGET),
            ("GPU_TEXTUREUSAGE_GRAPHICS_STORAGE_READ", cls.GRAPHICS_STORAGE_READ),
            ("GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ", cls.COMPUTE_STORAGE_READ),
            ("GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE", cls.COMPUTE_STORAGE_WRITE),
        )
        for symbol, flag in mapping:
            if mask & int(getattr(SDL, symbol)):
                result |= flag

        return result

    def _to_sdl(self) -> int:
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
            if self & flag:
                result |= int(getattr(SDL, symbol))

        return result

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

    def __init__(self, handle: wgpu.GPUTexture, options: GPUTextureOptions) -> None:
        """생성된 네이티브 텍스처 핸들을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 텍스처
            options: 유형·크기·픽셀 형식·용도·밉맵·레이어/깊이 옵션
        """
        self._handle: wgpu.GPUTexture | None = handle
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

    @property
    def _native_texture(self) -> wgpu.GPUTexture:
        if self._handle is None:
            raise RuntimeError("GPU 텍스처가 이미 해제되었습니다.")

        return self._handle

    @property
    def _native_handle(self) -> SDL.GPUTexture:
        # SDL 텍스처를 요구하는 미이전 코드에 wgpu 텍스처가 전달되지 않도록 여기서 차단합니다.
        if self._handle is None:
            raise RuntimeError("GPU 텍스처가 이미 해제되었습니다.")

        raise NotImplementedError("아직 wgpu로 이전되지 않은 GPU 기능입니다.")
