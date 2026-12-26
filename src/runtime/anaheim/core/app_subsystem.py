"""
앱의 프레임 갱신에 참여하는 서브시스템을 정의합니다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .subsystem import Subsystem
from .system_status import SystemStatus

if TYPE_CHECKING:
    from .system_context import SystemContext


class AppSubsystem(Subsystem):
    """앱의 사전, 고정 주기, 일반, 후처리 갱신 콜백을 제공합니다."""

    def on_early_update(self, context: SystemContext) -> SystemStatus:
        """앱의 프레임 갱신이 시작될 때 호출됩니다.

        Args:
            context: 엔진과 앱의 서브시스템을 조회할 실행 컨텍스트

        Returns:
            다음 단계의 진행 여부
        """
        return SystemStatus.CONTINUE

    def on_fixed_update(self, context: SystemContext) -> SystemStatus:
        """앱의 고정 갱신 단계에서 호출됩니다.

        Args:
            context: 엔진과 앱의 서브시스템을 조회할 실행 컨텍스트

        Returns:
            다음 단계의 진행 여부
        """
        return SystemStatus.CONTINUE

    def on_update(self, context: SystemContext) -> SystemStatus:
        """앱의 일반 프레임 갱신 단계에서 호출됩니다.

        Args:
            context: 엔진과 앱의 서브시스템을 조회할 실행 컨텍스트

        Returns:
            다음 단계의 진행 여부
        """
        return SystemStatus.CONTINUE

    def on_late_update(self, context: SystemContext) -> SystemStatus:
        """앱의 일반 프레임 갱신이 끝난 뒤 호출됩니다.

        Args:
            context: 엔진과 앱의 서브시스템을 조회할 실행 컨텍스트

        Returns:
            다음 단계의 진행 여부
        """
        return SystemStatus.CONTINUE
