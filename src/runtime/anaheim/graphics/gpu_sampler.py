"""SDL3 GPU 샘플러 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_resource import GPUResource
from .gpu_types import GPUFilter, GPUSamplerAddressMode, GPUSamplerMipmapMode

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


@dataclass(frozen=True, slots=True)
class GPUSamplerCreateInfo:
    """텍스처 샘플러 생성 옵션을 정의합니다."""

    min_filter: GPUFilter = GPUFilter.LINEAR
    """축소 필터링 방식."""

    mag_filter: GPUFilter = GPUFilter.LINEAR
    """확대 필터링 방식."""

    mipmap_mode: GPUSamplerMipmapMode = GPUSamplerMipmapMode.LINEAR
    """밉맵 보간 방식."""

    address_mode_u: GPUSamplerAddressMode = GPUSamplerAddressMode.CLAMP_TO_EDGE
    """U 좌표 범위 이탈 처리 방식."""

    address_mode_v: GPUSamplerAddressMode = GPUSamplerAddressMode.CLAMP_TO_EDGE
    """V 좌표 범위 이탈 처리 방식."""

    address_mode_w: GPUSamplerAddressMode = GPUSamplerAddressMode.CLAMP_TO_EDGE
    """W 좌표 범위 이탈 처리 방식."""


class GPUSampler(GPUResource):
    """셰이더 텍스처 샘플링에 사용하는 GPU 샘플러 핸들을 관리합니다."""

    def __init__(self, device: GPUDevice, handle: SDL.GPUSampler) -> None:
        """생성된 네이티브 샘플러 핸들을 감싸 초기화합니다.

        Args:
            device: 해당 샘플러를 소유하는 GPU 장치
            handle: SDL3 GPU 샘플러 네이티브 핸들
        """
        super().__init__(device)
        self._handle: SDL.GPUSampler | None = handle

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 샘플러 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def close(self) -> None:
        """네이티브 GPU 샘플러 핸들을 해제합니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
        """
        handle: SDL.GPUSampler | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUSampler(self._device._require_open(), handle)
        self._handle = None

    def _require_open(self) -> SDL.GPUSampler:
        if self._handle is None:
            raise RuntimeError("GPU 샘플러가 이미 해제되었습니다.")

        return self._handle
