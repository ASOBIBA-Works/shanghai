"""GPU 버퍼와 텍스처 등이 공유하는 리소스 수명 계약을 정의합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


class GPUResource(ABC):
    """GPU 장치에서 생성한 리소스의 공통 해제 계약을 제공합니다."""

    @property
    @abstractmethod
    def is_valid(self) -> bool:
        """해당 리소스의 네이티브 핸들이 아직 유효한지 반환합니다."""
        ...

    @abstractmethod
    def release(self, device: GPUDevice) -> None:
        """해당 리소스가 보유한 GPU 핸들을 해제합니다.

        Args:
            device: 해당 리소스를 생성한 GPU 장치
        """
        ...


def _validate_byte_range(total_size: int, offset: int, size: int, label: str) -> None:
    if offset < 0 or size <= 0 or offset + size > total_size:
        raise ValueError(f"{label} 오프셋 또는 크기가 유효 범위를 벗어났습니다.")
