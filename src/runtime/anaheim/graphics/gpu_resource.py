"""GPU 버퍼와 텍스처 등이 공유하는 리소스 수명 계약을 정의합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


class GPUResource(ABC):
    """GPU 장치가 소유하거나 생성한 리소스의 공통 해제 계약을 제공합니다."""

    def __init__(self, device: GPUDevice) -> None:
        """리소스를 생성한 GPU 장치를 연결합니다.

        Args:
            device: 해당 리소스를 소유하는 GPU 장치
        """
        self._device: GPUDevice = device

    @property
    def device(self) -> GPUDevice:
        """해당 리소스를 생성한 GPU 장치를 반환합니다."""
        return self._device

    @property
    @abstractmethod
    def is_valid(self) -> bool:
        """해당 리소스의 네이티브 핸들이 아직 유효한지 반환합니다."""
        ...

    @abstractmethod
    def close(self) -> None:
        """해당 리소스가 보유한 GPU 핸들을 해제합니다."""
        ...
