"""
서브시스템의 생명주기와 실행 우선순위를 정의합니다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .system_context import SystemContext
    from .system_status import SystemStatus


class Subsystem(ABC):
    """시스템이 관리하는 서브시스템의 공통 계약을 정의합니다."""

    def __init__(self, priority: int = 0) -> None:
        """서브시스템의 실행 우선순위를 설정합니다.

        Args:
            priority: 값이 작을수록 먼저 시작하는 우선순위
        """
        self._priority = priority

    @property
    def priority(self) -> int:
        """값이 작을수록 먼저 실행되는 우선순위를 반환합니다."""
        return self._priority

    @abstractmethod
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """시스템이 해당 서브시스템을 초기화할 때 호출됩니다.

        Args:
            context: 실행 중인 시스템과 서브시스템을 조회할 수 있는 컨텍스트

        Returns:
            초기화 이후 시스템이 계속 진행할지 나타내는 상태
        """
        ...

    @abstractmethod
    def on_shutdown(self, context: SystemContext) -> None:
        """시작을 시도한 서브시스템을 정리할 때 호출됩니다.

        Args:
            context: 실행 중인 시스템과 서브시스템을 조회할 수 있는 컨텍스트

        Note:
            초기화 도중 실패한 경우에도 호출되므로 획득한 자원만 해제합니다.
        """
        ...
