"""GPU 패스의 공통 핸들과 종료 상태 계약을 정의합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod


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

    def _require_active(self) -> None:
        if self._handle is None:
            raise RuntimeError("이미 종료된 GPU 패스에는 명령을 기록할 수 없습니다.")

    @abstractmethod
    def _end(self) -> None:
        """네이티브 GPU 패스를 종료하고 내부 상태를 갱신합니다."""
        ...
