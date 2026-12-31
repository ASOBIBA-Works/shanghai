"""
서브시스템을 묶어 설치하고 제거하는 플러그인의 계약을 정의합니다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .system_context import SystemContext


class Plugin(ABC):
    """관련 서브시스템을 함께 등록하는 플러그인의 공통 계약을 정의합니다."""

    @abstractmethod
    def on_install(self, context: SystemContext) -> None:
        """시스템을 시작하기 전에 해당 플러그인을 설치할 때 호출됩니다.

        Args:
            context: 서브시스템을 등록할 엔진과 앱을 담은 컨텍스트
        """
        ...

    @abstractmethod
    def on_uninstall(self, context: SystemContext) -> None:
        """시스템을 시작하기 전에 해당 플러그인을 제거할 때 호출됩니다.

        Args:
            context: 서브시스템을 제거할 엔진과 앱을 담은 컨텍스트
        """
        ...
