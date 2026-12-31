"""시스템과 서브시스템, 실행 컨텍스트 및 플러그인의 계약을 정의하고 엔진과 앱의 실행 제어를 제공합니다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, override


class SystemStatus(Enum):
    """시스템 처리의 종료 여부를 정의합니다."""

    SUCCESS = 0
    """성공으로 종료하는 상태를 의미합니다."""

    FAILURE = 1
    """실패로 종료하는 상태를 의미합니다."""

    CONTINUE = 2
    """처리를 계속하는 상태를 의미합니다."""


@dataclass(frozen=True, slots=True)
class SystemContext:
    """한 번의 실행에서 엔진과 앱 및 각 서브시스템에 접근하는 기능을 제공합니다."""

    engine: Engine
    """앱 실행을 구동하는 엔진."""

    app: App
    """엔진이 구동하는 앱."""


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


class System[TSubsystem: Subsystem]:
    """서브시스템을 소유하고 우선순위에 따라 실행합니다."""

    _subsystem_base: ClassVar[type[Subsystem]] = Subsystem

    def __init__(self) -> None:
        """서브시스템을 등록할 수 있도록 초기화합니다."""
        self._subsystems: dict[type[TSubsystem], TSubsystem] = {}
        self._is_running = False
        self._is_dispatching = False

    @property
    def is_running(self) -> bool:
        """서브시스템 초기화가 끝나고 실행 중인지 반환합니다."""
        return self._is_running

    @property
    def is_dispatching(self) -> bool:
        """서브시스템 콜백을 처리 중인지 반환합니다."""
        return self._is_dispatching

    def add_subsystem(self, subsystem_type: type[TSubsystem]) -> TSubsystem:
        """시작 전에 지정한 타입의 서브시스템을 등록합니다.

        Args:
            subsystem_type: 인자 없이 생성할 수 있는 서브시스템 타입

        Returns:
            새 서브시스템, 같은 타입이 이미 등록되어 있으면 기존 서브시스템

        Raises:
            RuntimeError: 실행 중이거나 콜백 처리 중에 호출하는 경우
            TypeError: 해당 시스템이 소유할 수 없는 서브시스템 타입인 경우
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 새 서브시스템을 등록할 수 없습니다.")

        if self.is_running:
            raise RuntimeError("시스템을 실행하는 동안에는 새 서브시스템을 등록할 수 없습니다.")

        if not issubclass(subsystem_type, self._subsystem_base):
            raise TypeError(f"{type(self).__name__}에 등록할 수 없는 서브시스템 타입입니다: {subsystem_type.__name__}")

        existing = self.get_subsystem(subsystem_type)
        if existing is not None:
            return existing

        subsystem = subsystem_type()
        self._subsystems[subsystem_type] = subsystem
        return subsystem

    def remove_subsystem(self, subsystem_type: type[TSubsystem]) -> None:
        """시작 전에 지정한 타입의 서브시스템을 등록에서 제거합니다.

        Args:
            subsystem_type: 제거할 서브시스템의 정확한 타입

        Raises:
            RuntimeError: 실행 중이거나 콜백 처리 중에 제거하는 경우
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 서브시스템을 제거할 수 없습니다.")

        if self.is_running:
            raise RuntimeError("시스템을 실행하는 동안에는 서브시스템을 제거할 수 없습니다.")

        self._subsystems.pop(subsystem_type, None)

    def has_subsystem(self, subsystem_type: type[TSubsystem]) -> bool:
        """지정한 타입의 서브시스템이 등록되어 있는지 반환합니다.

        Args:
            subsystem_type: 확인할 서브시스템의 정확한 타입

        Returns:
            해당 타입이 등록되어 있으면 True, 아니면 False
        """
        return subsystem_type in self._subsystems

    def get_subsystem(self, subsystem_type: type[TSubsystem]) -> TSubsystem | None:
        """지정한 타입으로 등록된 서브시스템을 조회합니다.

        Args:
            subsystem_type: 조회할 서브시스템의 정확한 타입

        Returns:
            해당 타입으로 등록된 서브시스템, 없으면 None
        """
        subsystem = self._subsystems.get(subsystem_type)
        if isinstance(subsystem, subsystem_type):
            return subsystem

        return None

    def startup(self, context: SystemContext) -> SystemStatus:
        """서브시스템을 우선순위에 따라 초기화합니다.

        Args:
            context: 콜백에 전달할 실행 컨텍스트

        Returns:
            처음 받은 종료 상태, 모두 초기화했거나 실행 중이면 CONTINUE

        Raises:
            RuntimeError: 콜백 처리 중에 호출하는 경우

        Note:
            도중에 종료 상태가 반환되거나 예외가 발생하면 시작을 시도한 서브시스템을
            역순으로 정리하고 등록은 유지합니다. 우선순위가 같으면 등록 순서를 따릅니다.
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 시스템을 시작할 수 없습니다.")

        if self._is_running:
            return SystemStatus.CONTINUE

        self._is_dispatching = True
        try:
            ordered = sorted(self._subsystems.items(), key=lambda entry: entry[1].priority)
            self._subsystems = dict(ordered)
            with ExitStack() as cleanup:
                for subsystem in self._subsystems.values():
                    cleanup.callback(subsystem.on_shutdown, context)
                    status: SystemStatus = subsystem.on_startup(context)
                    if status is not SystemStatus.CONTINUE:
                        return status

                cleanup.pop_all()
                self._is_running = True
        finally:
            self._is_dispatching = False

        return SystemStatus.CONTINUE

    def routine(self, context: SystemContext) -> SystemStatus:
        """한 프레임의 기본 실행 단계에서 계속 진행 상태를 반환합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            시스템 처리를 계속하는 상태
        """
        return SystemStatus.CONTINUE

    def shutdown(self, context: SystemContext) -> None:
        """시작한 서브시스템을 역순으로 종료하고 등록을 비웁니다.

        Args:
            context: 종료 콜백에 전달할 실행 컨텍스트

        Raises:
            RuntimeError: 콜백 처리 중에 종료하는 경우
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 시스템을 종료할 수 없습니다.")

        self._is_dispatching = True
        try:
            if self._is_running:
                with ExitStack() as cleanup:
                    for subsystem in self._subsystems.values():
                        cleanup.callback(subsystem.on_shutdown, context)
        finally:
            self._subsystems.clear()
            self._is_running = False
            self._is_dispatching = False

    def _dispatch[TEntry: Subsystem](
        self,
        context: SystemContext,
        subsystem_type: type[TEntry],
        step: Callable[[TEntry, SystemContext], SystemStatus],
    ) -> SystemStatus:
        """실행 중인 서브시스템에 지정한 단계를 우선순위 순으로 실행합니다.

        Args:
            context: 콜백에 전달할 실행 컨텍스트
            subsystem_type: 실행 단계에 참여할 서브시스템의 기반 타입
            step: 서브시스템과 실행 컨텍스트를 받아 다음 진행 상태를 반환하는 함수

        Returns:
            처음 받은 종료 상태, 모두 실행하면 CONTINUE

        Raises:
            RuntimeError: 시스템이 실행 중이 아니거나 콜백 처리 중인 경우
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 실행 단계를 처리할 수 없습니다.")

        if not self._is_running:
            raise RuntimeError("서브시스템 실행 단계를 처리하기 전에 시스템을 시작해야 합니다.")

        self._is_dispatching = True
        try:
            for subsystem in self._subsystems.values():
                if not isinstance(subsystem, subsystem_type):
                    continue

                status: SystemStatus = step(subsystem, context)
                if status is not SystemStatus.CONTINUE:
                    return status
        finally:
            self._is_dispatching = False

        return SystemStatus.CONTINUE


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

    def __init__(self) -> None:
        """고정 갱신 반복 조건이 연결되지 않은 상태로 초기화합니다."""
        super().__init__()
        self._fixed_step_consumer: Callable[[], bool] | None = None

    def set_fixed_step_consumer(self, consumer: Callable[[], bool] | None) -> None:
        """고정 갱신의 반복 여부를 결정하는 콜백을 설정합니다.

        Args:
            consumer: 고정 갱신 한 단계를 소비하면 True를 반환하는 콜백, None이면 해제
        """
        self._fixed_step_consumer = consumer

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
            고정 갱신 콜백이 연결되어 있으면 콜백이 False를 반환할 때까지 반복하고, 없으면 한 번만 실행합니다.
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
        if self._fixed_step_consumer is None:
            return self._dispatch(context, AppSubsystem, _fixed_update)

        while self._fixed_step_consumer():
            status: SystemStatus = self._dispatch(context, AppSubsystem, _fixed_update)
            if status is not SystemStatus.CONTINUE:
                return status

        return SystemStatus.CONTINUE


class Engine(System[EngineSubsystem]):
    """엔진 서브시스템과 앱의 실행 순서를 제어합니다."""

    _subsystem_base: ClassVar[type[Subsystem]] = EngineSubsystem

    @override
    def add_subsystem[TEntry: EngineSubsystem](self, subsystem_type: type[TEntry]) -> TEntry:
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

        raise TypeError(f"등록된 {type(subsystem).__name__}이 {subsystem_type.__name__} 타입이 아닙니다.")

    @override
    def get_subsystem[TEntry: EngineSubsystem](self, subsystem_type: type[TEntry]) -> TEntry | None:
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
            context, EngineSubsystem, lambda subsystem, ctx: subsystem.on_pre_tick(ctx)
        )
        if status is not SystemStatus.CONTINUE:
            return status

        status = self._dispatch(context, EngineSubsystem, lambda subsystem, ctx: subsystem.on_tick(ctx))
        if status is not SystemStatus.CONTINUE:
            return status

        status = context.app.routine(context)
        if status is not SystemStatus.CONTINUE:
            return status

        return self._dispatch(context, EngineSubsystem, lambda subsystem, ctx: subsystem.on_post_tick(ctx))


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
