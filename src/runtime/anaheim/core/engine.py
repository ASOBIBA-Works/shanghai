"""
엔진과 앱을 실행하고 프레임 생명주기를 제어합니다.
"""

from contextlib import ExitStack
from typing import ClassVar, override

from .app import App
from .engine_subsystem import EngineSubsystem
from .subsystem import Subsystem
from .system import System
from .system_context import SystemContext
from .system_status import SystemStatus


class Engine(System[EngineSubsystem]):
    """엔진 서브시스템과 앱의 실행 순서를 제어합니다."""

    _subsystem_base: ClassVar[type[Subsystem]] = EngineSubsystem

    @override
    def add_subsystem[TEntry: EngineSubsystem](
        self,
        subsystem_type: type[TEntry]) -> TEntry:
        """시작 전에 지정한 타입의 엔진 서브시스템을 등록합니다.

        Args:
            subsystem_type: 인자 없이 생성할 수 있는 엔진 서브시스템 타입

        Returns:
            새 엔진 서브시스템, 같은 타입이 이미 등록되어 있으면 기존 서브시스템

        Raises:
            RuntimeError: 실행 중이거나 콜백 처리 중에 호출하는 경우
            TypeError: 엔진 서브시스템 타입이 아닌 경우
        """
        subsystem = super().add_subsystem(subsystem_type)
        if isinstance(subsystem, subsystem_type):
            return subsystem

        raise TypeError(
            f"등록된 {type(subsystem).__name__}이 {subsystem_type.__name__} 타입이 아닙니다.")

    @override
    def get_subsystem[TEntry: EngineSubsystem](
        self,
        subsystem_type: type[TEntry]) -> TEntry | None:
        """지정한 타입으로 등록된 엔진 서브시스템을 조회합니다.

        Args:
            subsystem_type: 조회할 엔진 서브시스템의 정확한 타입

        Returns:
            해당 타입으로 등록된 엔진 서브시스템, 없으면 None
        """
        subsystem = super().get_subsystem(subsystem_type)
        if isinstance(subsystem, subsystem_type):
            return subsystem

        return None

    def run(self, app: App) -> int:
        """엔진과 앱을 시작하고 종료 상태를 받을 때까지 프레임을 실행합니다.

        Args:
            app: 엔진이 구동할 앱

        Returns:
            종료 상태에 해당하는 정수 코드

        Raises:
            RuntimeError: 엔진이나 앱이 이미 실행 중이거나 콜백 처리 중인 경우
        """
        if self.is_dispatching or app.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 새 실행을 시작할 수 없습니다.")

        if self.is_running or app.is_running:
            raise RuntimeError("실행 중인 엔진이나 앱으로 새 실행을 시작할 수 없습니다.")

        context = SystemContext(self, app)
        with ExitStack() as shutdown:
            shutdown.callback(self.shutdown, context)
            status: SystemStatus = self.startup(context)
            if status is not SystemStatus.CONTINUE:
                return status.value

            shutdown.callback(app.shutdown, context)
            status = app.startup(context)
            while status is SystemStatus.CONTINUE:
                status = self.routine(context)

            return status.value

    @override
    def routine(self, context: SystemContext) -> SystemStatus:
        """엔진 전처리와 일반 처리, 앱 갱신, 엔진 후처리를 순서대로 실행합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            처음 받은 종료 상태, 모든 단계를 마치면 CONTINUE

        Raises:
            RuntimeError: 콜백 처리 중이거나 엔진이 실행 중이 아니거나 컨텍스트 엔진이 다른 경우
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 실행 단계를 처리할 수 없습니다.")

        if not self.is_running:
            raise RuntimeError("엔진 프레임을 실행하기 전에 엔진을 시작해야 합니다.")

        if context.engine is not self:
            raise RuntimeError("엔진 프레임을 실행할 컨텍스트의 엔진이 일치하지 않습니다.")

        status: SystemStatus = self._dispatch(
            context,
            EngineSubsystem,
            lambda subsystem, ctx: subsystem.on_pre_tick(ctx))
        if status is not SystemStatus.CONTINUE:
            return status

        status = self._dispatch(
            context,
            EngineSubsystem,
            lambda subsystem, ctx: subsystem.on_tick(ctx))
        if status is not SystemStatus.CONTINUE:
            return status

        status = context.app.routine(context)
        if status is not SystemStatus.CONTINUE:
            return status

        return self._dispatch(
            context,
            EngineSubsystem,
            lambda subsystem, ctx: subsystem.on_post_tick(ctx))
