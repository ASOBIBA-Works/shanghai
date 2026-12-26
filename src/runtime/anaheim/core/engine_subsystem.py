"""
앱의 프레임 갱신 전후에 실행되는 엔진 서브시스템을 정의합니다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .subsystem import Subsystem
from .system_status import SystemStatus

if TYPE_CHECKING:
    from .system_context import SystemContext


class EngineSubsystem(Subsystem):
    """엔진 프레임의 전처리, 일반 처리, 후처리 콜백을 제공합니다."""

    def on_pre_tick(self, context: SystemContext) -> SystemStatus:
        """엔진이 프레임 처리를 시작할 때 호출됩니다.

        Args:
            context: 엔진과 앱의 서브시스템을 조회할 실행 컨텍스트

        Returns:
            다음 단계의 진행 여부
        """
        return SystemStatus.CONTINUE

    def on_tick(self, context: SystemContext) -> SystemStatus:
        """앱을 갱신하기 전 엔진의 일반 처리 단계에서 호출됩니다.

        Args:
            context: 엔진과 앱의 서브시스템을 조회할 실행 컨텍스트

        Returns:
            다음 단계의 진행 여부
        """
        return SystemStatus.CONTINUE

    def on_post_tick(self, context: SystemContext) -> SystemStatus:
        """앱의 프레임 갱신이 끝난 뒤 호출됩니다.

        Args:
            context: 엔진과 앱의 서브시스템을 조회할 실행 컨텍스트

        Returns:
            다음 단계의 진행 여부
        """
        return SystemStatus.CONTINUE
