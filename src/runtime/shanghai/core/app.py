"""
앱 서브시스템의 프레임 갱신을 제어합니다.
"""

from typing import ClassVar, override

from .app_subsystem import AppSubsystem
from .subsystem import Subsystem
from .system import System
from .system_context import SystemContext
from .system_status import SystemStatus
from .time_subsystem import TimeSubsystem


def _early_update(subsystem: AppSubsystem, context: SystemContext) -> SystemStatus:
    return subsystem.on_early_update(context)


def _fixed_update(subsystem: AppSubsystem, context: SystemContext) -> SystemStatus:
    return subsystem.on_fixed_update(context)


def _update(subsystem: AppSubsystem, context: SystemContext) -> SystemStatus:
    return subsystem.on_update(context)


def _late_update(subsystem: AppSubsystem, context: SystemContext) -> SystemStatus:
    return subsystem.on_late_update(context)


class App(System[AppSubsystem]):
    """앱 서브시스템을 관리하고 한 프레임의 갱신 단계를 실행합니다."""

    _subsystem_base: ClassVar[type[Subsystem]] = AppSubsystem

    @override
    def add_subsystem[TEntry: AppSubsystem](self, subsystem_type: type[TEntry]) -> TEntry:
        """시작 전에 지정한 타입의 앱 서브시스템을 등록합니다.

        Args:
            subsystem_type: 인자 없이 생성할 수 있는 앱 서브시스템 타입

        Returns:
            새 앱 서브시스템, 같은 타입이 이미 등록되어 있으면 기존 서브시스템

        Raises:
            RuntimeError: 실행 중이거나 콜백 처리 중에 호출하는 경우
            TypeError: 앱 서브시스템 타입이 아닌 경우
        """
        subsystem = super().add_subsystem(subsystem_type)
        if isinstance(subsystem, subsystem_type):
            return subsystem

        raise TypeError(f"등록된 {type(subsystem).__name__}이 {subsystem_type.__name__} 타입이 아닙니다.")

    @override
    def get_subsystem[TEntry: AppSubsystem](self, subsystem_type: type[TEntry]) -> TEntry | None:
        """지정한 타입으로 등록된 앱 서브시스템을 조회합니다.

        Args:
            subsystem_type: 조회할 앱 서브시스템의 정확한 타입

        Returns:
            해당 타입으로 등록된 앱 서브시스템, 없으면 None
        """
        subsystem = super().get_subsystem(subsystem_type)
        if isinstance(subsystem, subsystem_type):
            return subsystem

        return None

    @override
    def routine(self, context: SystemContext) -> SystemStatus:
        """사전, 고정, 일반, 후처리 갱신을 순서대로 실행합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            처음 받은 종료 상태, 모든 단계를 마치면 CONTINUE

        Raises:
            RuntimeError: 앱이 실행 중이 아니거나 콜백 처리 중인 경우

        Note:
            엔진에 TimeSubsystem이 있으면 누적된 시간만큼 고정 갱신을 반복하고, 없으면 한 번만 실행합니다.
        """
        status: SystemStatus = self._dispatch(context, AppSubsystem, _early_update)
        if status is not SystemStatus.CONTINUE:
            return status

        status = self._run_fixed_updates(context)
        if status is not SystemStatus.CONTINUE:
            return status

        status = self._dispatch(context, AppSubsystem, _update)
        if status is not SystemStatus.CONTINUE:
            return status

        return self._dispatch(context, AppSubsystem, _late_update)

    def _run_fixed_updates(self, context: SystemContext) -> SystemStatus:
        time_subsystem: TimeSubsystem | None = context.engine.get_subsystem(TimeSubsystem)
        if time_subsystem is None:
            return self._dispatch(context, AppSubsystem, _fixed_update)

        while time_subsystem._consume_fixed_step():
            status: SystemStatus = self._dispatch(context, AppSubsystem, _fixed_update)
            if status is not SystemStatus.CONTINUE:
                return status

        return SystemStatus.CONTINUE
