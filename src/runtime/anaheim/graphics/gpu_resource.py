"""GPU 버퍼와 텍스처 등이 공유하는 리소스 수명 계약을 정의합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Final

import wgpu

if TYPE_CHECKING:
    from .gpu_device import GPUDevice

_COPY_ALIGNMENT: Final[int] = 4
"""wgpu가 버퍼 쓰기와 복사의 오프셋·크기에 요구하는 바이트 정렬."""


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


def _align_copy_size(size: int) -> int:
    return (size + _COPY_ALIGNMENT - 1) // _COPY_ALIGNMENT * _COPY_ALIGNMENT


def _validate_copy_alignment(total_size: int, offset: int, size: int, label: str) -> None:
    if offset % _COPY_ALIGNMENT != 0:
        raise ValueError(f"{label} 오프셋은 {_COPY_ALIGNMENT}의 배수여야 합니다.")

    # 버퍼 끝에 닿는 범위는 늘어난 바이트가 할당 시 확보한 여유 공간에 들어가므로 정렬되지 않아도 됩니다.
    if size % _COPY_ALIGNMENT != 0 and offset + size != total_size:
        raise ValueError(f"{label} 끝까지 쓰지 않는 크기는 {_COPY_ALIGNMENT}의 배수여야 합니다.")


def _write_native_buffer(device: GPUDevice, buffer: wgpu.GPUBuffer, offset: int, data: bytes) -> None:
    padded: bytes = data.ljust(_align_copy_size(len(data)), b"\0")
    try:
        device._native_device.queue.write_buffer(buffer, offset, padded)
    except wgpu.GPUError as error:
        raise RuntimeError(f"GPU 버퍼 쓰기에 실패했습니다. {error}") from error
