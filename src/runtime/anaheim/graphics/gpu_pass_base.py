"""GPU 패스의 공통 기록 상태와 수명 계약을 정의합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gpu_command_buffer import GPUCommandBuffer


class GPUPassBase(ABC):
    """명령 버퍼가 시작하고 종료하는 GPU 패스의 공통 상태를 제공합니다."""

    def __init__(self, command_buffer: GPUCommandBuffer) -> None:
        """패스 명령을 기록할 명령 버퍼를 연결합니다.

        Args:
            command_buffer: 해당 패스가 속한 GPU 명령 버퍼
        """
        self._command_buffer: GPUCommandBuffer = command_buffer
        self._is_ended: bool = False

    @property
    def command_buffer(self) -> GPUCommandBuffer:
        """해당 패스 명령을 기록하는 명령 버퍼를 반환합니다."""
        return self._command_buffer

    @property
    def is_ended(self) -> bool:
        """해당 패스가 종료되었는지 반환합니다."""
        return self._is_ended

    def _validate_recording(self) -> None:
        if self._is_ended:
            raise RuntimeError("이미 종료된 GPU 패스에는 명령을 기록할 수 없습니다.")

    @abstractmethod
    def _end(self) -> None:
        """네이티브 SDL3 GPU 패스를 종료하고 내부 상태를 갱신합니다."""
        ...
