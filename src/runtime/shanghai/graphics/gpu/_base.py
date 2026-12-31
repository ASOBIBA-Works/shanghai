"""GPU 리소스와 패스가 공유하는 수명 계약을 정의합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._device import GPUDevice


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


class GPUPassBase[THandle](ABC):
    """명령 버퍼가 시작하고 종료하는 GPU 패스의 공통 핸들과 상태를 제공합니다."""

    def __init__(self, handle: THandle) -> None:
        """활성 네이티브 패스 핸들을 감싸 초기화합니다.

        Args:
            handle: 활성 네이티브 패스 핸들
        """
        self._handle: THandle | None = handle

    @property
    def is_ended(self) -> bool:
        """해당 패스가 종료되었는지 반환합니다."""
        return self._handle is None

    @property
    def _native_handle(self) -> THandle:
        if self._handle is None:
            raise RuntimeError("이미 종료된 GPU 패스에는 명령을 기록할 수 없습니다.")

        return self._handle

    def _require_open(self) -> None:
        if self._handle is None:
            raise RuntimeError("이미 종료된 GPU 패스에는 명령을 기록할 수 없습니다.")

    @abstractmethod
    def _end(self) -> None:
        """네이티브 GPU 패스를 종료하고 내부 상태를 갱신합니다."""
        ...
