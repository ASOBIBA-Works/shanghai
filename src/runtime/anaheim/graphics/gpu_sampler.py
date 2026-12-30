"""GPU 샘플러 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, override

from .gpu_resource import GPUResource

if TYPE_CHECKING:
    import wgpu

    from .gpu_device import GPUDevice


class GPUFilter(Enum):
    """텍스처 샘플링 필터링 방식을 정의합니다."""

    NEAREST = auto()
    """가장 가까운 텍셀을 선택함을 의미합니다."""

    LINEAR = auto()
    """주변 텍셀을 선형 보간함을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUFilter.NEAREST:
                return "nearest"
            case GPUFilter.LINEAR:
                return "linear"


class GPUSamplerMipmapMode(Enum):
    """밉맵 레벨 선택 필터링 방식을 정의합니다."""

    NEAREST = auto()
    """가장 가까운 밉맵 레벨을 선택함을 의미합니다."""

    LINEAR = auto()
    """인접한 두 밉맵 레벨을 선형 보간함을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUSamplerMipmapMode.NEAREST:
                return "nearest"
            case GPUSamplerMipmapMode.LINEAR:
                return "linear"


class GPUSamplerAddressMode(Enum):
    """UV 범위를 벗어난 텍스처 좌표 처리 방식을 정의합니다."""

    REPEAT = auto()
    """텍스처를 반복함을 의미합니다."""

    MIRRORED_REPEAT = auto()
    """텍스처를 뒤집어 반복함을 의미합니다."""

    CLAMP_TO_EDGE = auto()
    """가장자리 텍셀 색상으로 고정함을 의미합니다."""

    def _to_wgpu(self) -> str:
        match self:
            case GPUSamplerAddressMode.REPEAT:
                return "repeat"
            case GPUSamplerAddressMode.MIRRORED_REPEAT:
                return "mirror-repeat"
            case GPUSamplerAddressMode.CLAMP_TO_EDGE:
                return "clamp-to-edge"


@dataclass(frozen=True, slots=True)
class GPUSamplerOptions:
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

    def __init__(self, handle: wgpu.GPUSampler) -> None:
        """생성된 네이티브 샘플러 핸들을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 샘플러
        """
        self._handle: wgpu.GPUSampler | None = handle

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 샘플러 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 GPU 샘플러 핸들을 해제합니다.

        Args:
            device: 해당 샘플러를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
        """
        # wgpu 샘플러에는 destroy()가 없어 참조를 놓으면 네이티브 샘플러가 해제됩니다.
        self._handle = None

    @property
    def _native_sampler(self) -> wgpu.GPUSampler:
        if self._handle is None:
            raise RuntimeError("GPU 샘플러가 이미 해제되었습니다.")

        return self._handle
