"""코어 시스템, 서브시스템, 컨텍스트 및 상태 계층을 검증합니다."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any, cast, override

import pytest

from shanghai.core import App, Engine, Subsystem, System, SystemContext, SystemStatus


class _RecordingSubsystem(Subsystem):
    """호출 기록과 반환 상태, 예외를 제어하는 테스트용 서브시스템."""

    events: list[str] = []
    startup_results: dict[str, SystemStatus | BaseException] = {}
    shutdown_errors: dict[str, BaseException] = {}

    def __init__(self, label: str, priority: int = 0) -> None:
        super().__init__(priority)
        self.label: str = label

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        self.events.append(f"start:{self.label}")
        outcome: SystemStatus | BaseException = self.startup_results.get(self.label, SystemStatus.CONTINUE)
        if isinstance(outcome, BaseException):
            raise outcome

        return outcome

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        self.events.append(f"stop:{self.label}")
        error: BaseException | None = self.shutdown_errors.get(self.label)
        if error is not None:
            raise error


class _BaseDummySubsystem(_RecordingSubsystem):
    """정확한 타입 일치 조회 검증용 기반 서브시스템."""

    def __init__(self) -> None:
        super().__init__("base", 0)


class _ChildDummySubsystem(_BaseDummySubsystem):
    """정확한 타입 일치 조회 검증용 파생 서브시스템."""

    def __init__(self) -> None:
        _RecordingSubsystem.__init__(self, "child", 0)


class _LowPrioritySubsystem(_RecordingSubsystem):
    """먼저 실행되는 낮은 우선순위 숫자 서브시스템."""

    def __init__(self) -> None:
        super().__init__("low", -5)


class _DefaultPriorityASubsystem(_RecordingSubsystem):
    """동일 우선순위 첫 번째 등록 서브시스템."""

    def __init__(self) -> None:
        super().__init__("default_a", 0)


class _DefaultPriorityBSubsystem(_RecordingSubsystem):
    """동일 우선순위 두 번째 등록 서브시스템."""

    def __init__(self) -> None:
        super().__init__("default_b", 0)


class _HighPrioritySubsystem(_RecordingSubsystem):
    """마지막에 실행되는 높은 우선순위 숫자 서브시스템."""

    def __init__(self) -> None:
        super().__init__("high", 10)


class _UnrelatedType:
    """Subsystem 계층에 속하지 않는 잘못된 등록 타입."""


@pytest.fixture(autouse=True)
def _reset_recording() -> None:
    """테스트마다 기록용 클래스 상태를 초기화합니다."""
    _RecordingSubsystem.events = []
    _RecordingSubsystem.startup_results = {}
    _RecordingSubsystem.shutdown_errors = {}


@pytest.fixture
def context() -> SystemContext:
    """테스트용 엔진과 앱으로 구성된 실행 컨텍스트를 생성합니다."""
    return SystemContext(Engine(), App())


def test_system_status_integer_values() -> None:
    """SystemStatus 열거형 값이 종료 코드 계약과 일치하는지 검증합니다."""
    assert SystemStatus.SUCCESS.value == 0
    assert SystemStatus.FAILURE.value == 1
    assert SystemStatus.CONTINUE.value == 2


def test_system_context_is_frozen() -> None:
    """SystemContext가 불변 객체인지 검증합니다."""
    engine: Engine = Engine()
    app: App = App()
    ctx: SystemContext = SystemContext(engine, app)
    assert ctx.engine is engine
    assert ctx.app is app

    with pytest.raises(FrozenInstanceError):
        cast(Any, ctx).engine = Engine()


def test_subsystem_is_abstract_and_stores_priority() -> None:
    """Subsystem의 추상 계약과 우선순위 저장을 검증합니다."""
    with pytest.raises(TypeError):
        cast(Any, Subsystem)()

    class _IncompleteSubsystem(Subsystem):
        @override
        def on_startup(self, context: SystemContext) -> SystemStatus:
            return SystemStatus.CONTINUE

    with pytest.raises(TypeError):
        cast(Any, _IncompleteSubsystem)()

    default_sub: _DefaultPriorityASubsystem = _DefaultPriorityASubsystem()
    low_sub: _LowPrioritySubsystem = _LowPrioritySubsystem()
    high_sub: _HighPrioritySubsystem = _HighPrioritySubsystem()
    assert default_sub.priority == 0
    assert low_sub.priority == -5
    assert high_sub.priority == 10


def test_system_initial_state() -> None:
    """초기 생성 직후 System의 상태 플래그를 검증합니다."""
    system: System[Subsystem] = System()
    assert system.is_running is False
    assert system.is_dispatching is False


def test_add_has_get_remove_and_exact_type_matching() -> None:
    """서브시스템 등록, 중복 등록, 정확한 타입 조회, 제거 동작을 검증합니다."""
    system: System[Subsystem] = System()
    assert system.has_subsystem(_BaseDummySubsystem) is False
    assert system.get_subsystem(_BaseDummySubsystem) is None

    first: Subsystem = system.add_subsystem(_BaseDummySubsystem)
    duplicate: Subsystem = system.add_subsystem(_BaseDummySubsystem)
    assert duplicate is first
    assert system.has_subsystem(_BaseDummySubsystem) is True
    assert system.get_subsystem(_BaseDummySubsystem) is first

    # 기반 타입으로 등록된 항목은 파생 타입 조회에서 일치하지 않아야 합니다.
    assert system.has_subsystem(_ChildDummySubsystem) is False
    assert system.get_subsystem(_ChildDummySubsystem) is None

    child: Subsystem = system.add_subsystem(_ChildDummySubsystem)
    assert child is not first
    assert system.get_subsystem(_ChildDummySubsystem) is child

    system.remove_subsystem(_BaseDummySubsystem)
    assert system.has_subsystem(_BaseDummySubsystem) is False
    assert system.get_subsystem(_BaseDummySubsystem) is None
    assert system.has_subsystem(_ChildDummySubsystem) is True

    # 미등록 타입 제거는 예외 없이 무시됩니다.
    system.remove_subsystem(_BaseDummySubsystem)


def test_add_invalid_subsystem_type_raises_type_error() -> None:
    """소유할 수 없는 타입을 등록하면 TypeError가 발생하는지 검증합니다."""
    system: System[Subsystem] = System()
    with pytest.raises(TypeError):
        system.add_subsystem(cast(Any, _UnrelatedType))


def test_startup_orders_by_priority_and_registration_and_is_idempotent(context: SystemContext) -> None:
    """우선순위 오름차순과 안정 정렬, 실행 중 재호출 무동작을 검증합니다."""
    system: System[Subsystem] = System()
    system.add_subsystem(_HighPrioritySubsystem)
    system.add_subsystem(_DefaultPriorityASubsystem)
    system.add_subsystem(_LowPrioritySubsystem)
    system.add_subsystem(_DefaultPriorityBSubsystem)

    status: SystemStatus = system.startup(context)
    assert status is SystemStatus.CONTINUE
    assert system.is_running is True
    assert system.is_dispatching is False
    assert _RecordingSubsystem.events == [
        "start:low",
        "start:default_a",
        "start:default_b",
        "start:high",
    ]

    # 이미 실행 중이면 콜백을 다시 호출하지 않습니다.
    _RecordingSubsystem.events.clear()
    assert system.startup(context) is SystemStatus.CONTINUE
    assert _RecordingSubsystem.events == []


@pytest.mark.parametrize("early_status", [SystemStatus.SUCCESS, SystemStatus.FAILURE])
def test_startup_early_status_rolls_back_in_reverse_and_keeps_registration(
    context: SystemContext,
    early_status: SystemStatus,
) -> None:
    """시작 도중 종료 상태 반환 시 역순 정리와 등록 유지 여부를 검증합니다."""
    system: System[Subsystem] = System()
    system.add_subsystem(_LowPrioritySubsystem)
    system.add_subsystem(_DefaultPriorityASubsystem)
    system.add_subsystem(_HighPrioritySubsystem)
    _RecordingSubsystem.startup_results["default_a"] = early_status

    status: SystemStatus = system.startup(context)
    assert status is early_status
    assert system.is_running is False
    assert system.is_dispatching is False
    assert system.has_subsystem(_LowPrioritySubsystem) is True
    assert system.has_subsystem(_DefaultPriorityASubsystem) is True
    assert system.has_subsystem(_HighPrioritySubsystem) is True
    assert _RecordingSubsystem.events == [
        "start:low",
        "start:default_a",
        "stop:default_a",
        "stop:low",
    ]


def test_startup_exception_rolls_back_in_reverse_and_keeps_registration(context: SystemContext) -> None:
    """시작 도중 예외 발생 시 역순 정리와 등록 유지 및 상태 복구를 검증합니다."""
    system: System[Subsystem] = System()
    system.add_subsystem(_LowPrioritySubsystem)
    system.add_subsystem(_DefaultPriorityASubsystem)
    system.add_subsystem(_HighPrioritySubsystem)
    _RecordingSubsystem.startup_results["default_a"] = ValueError("시작 실패")

    with pytest.raises(ValueError, match="시작 실패"):
        system.startup(context)

    assert system.is_running is False
    assert system.is_dispatching is False
    assert system.has_subsystem(_HighPrioritySubsystem) is True
    assert _RecordingSubsystem.events == [
        "start:low",
        "start:default_a",
        "stop:default_a",
        "stop:low",
    ]


def test_cannot_mutate_subsystems_while_running(context: SystemContext) -> None:
    """실행 중에는 서브시스템 등록과 제거가 차단되는지 검증합니다."""
    system: System[Subsystem] = System()
    system.add_subsystem(_LowPrioritySubsystem)
    assert system.startup(context) is SystemStatus.CONTINUE

    with pytest.raises(RuntimeError):
        system.add_subsystem(_HighPrioritySubsystem)

    with pytest.raises(RuntimeError):
        system.remove_subsystem(_LowPrioritySubsystem)


def test_reentry_guards_during_dispatch(context: SystemContext) -> None:
    """콜백 처리 중 재진입 호출이 모두 RuntimeError로 차단되는지 검증합니다."""
    system: System[Subsystem] = System()
    errors: list[str] = []

    class _ReentrantSubsystem(Subsystem):
        @override
        def on_startup(self, context: SystemContext) -> SystemStatus:
            assert system.is_dispatching is True
            operations: list[tuple[str, Any]] = [
                ("add", lambda: system.add_subsystem(_HighPrioritySubsystem)),
                ("remove", lambda: system.remove_subsystem(_ReentrantSubsystem)),
                ("startup", lambda: system.startup(context)),
                ("shutdown", lambda: system.shutdown(context)),
                ("dispatch", lambda: system._dispatch(context, Subsystem, lambda _sub, _ctx: SystemStatus.CONTINUE)),
            ]
            for label, action in operations:
                with pytest.raises(RuntimeError):
                    action()
                errors.append(label)

            return SystemStatus.CONTINUE

        @override
        def on_shutdown(self, context: SystemContext) -> None:
            return None

    system.add_subsystem(_ReentrantSubsystem)
    assert system.startup(context) is SystemStatus.CONTINUE
    assert errors == ["add", "remove", "startup", "shutdown", "dispatch"]
    assert system.is_dispatching is False


def test_default_routine_returns_continue(context: SystemContext) -> None:
    """기본 System.routine이 CONTINUE를 반환하는지 검증합니다."""
    system: System[Subsystem] = System()
    assert system.routine(context) is SystemStatus.CONTINUE


def test_dispatch_requires_running_filters_type_and_recovers_on_exception(context: SystemContext) -> None:
    """_dispatch의 실행 전 가드, 타입 필터링, 조기 중단, 예외 복구를 검증합니다."""
    system: System[Subsystem] = System()
    system.add_subsystem(_HighPrioritySubsystem)
    system.add_subsystem(_LowPrioritySubsystem)
    system.add_subsystem(_BaseDummySubsystem)

    with pytest.raises(RuntimeError):
        system._dispatch(context, Subsystem, lambda _sub, _ctx: SystemStatus.CONTINUE)

    assert system.startup(context) is SystemStatus.CONTINUE
    _RecordingSubsystem.events.clear()

    def _record_step(sub: _RecordingSubsystem, _ctx: SystemContext) -> SystemStatus:
        _RecordingSubsystem.events.append(f"step:{sub.label}")
        if sub.label == "base":
            return SystemStatus.SUCCESS

        return SystemStatus.CONTINUE

    status: SystemStatus = system._dispatch(context, _RecordingSubsystem, _record_step)
    assert status is SystemStatus.SUCCESS
    assert _RecordingSubsystem.events == ["step:low", "step:base"]
    assert system.is_dispatching is False

    # 지정한 기반 타입과 일치하지 않는 서브시스템은 건너뜁니다.
    _RecordingSubsystem.events.clear()

    def _record_base(sub: _BaseDummySubsystem, _ctx: SystemContext) -> SystemStatus:
        _RecordingSubsystem.events.append(f"base:{sub.label}")
        return SystemStatus.CONTINUE

    status = system._dispatch(context, _BaseDummySubsystem, _record_base)
    assert status is SystemStatus.CONTINUE
    assert _RecordingSubsystem.events == ["base:base"]

    def _boom(_sub: Subsystem, _ctx: SystemContext) -> SystemStatus:
        raise RuntimeError("단계 오류")

    with pytest.raises(RuntimeError, match="단계 오류"):
        system._dispatch(context, Subsystem, _boom)

    assert system.is_dispatching is False


def test_shutdown_behavior_when_not_running_running_and_on_error(context: SystemContext) -> None:
    """미시작 종료, 역순 종료, 종료 중 예외 시 나머지 정리 보장을 검증합니다."""
    not_started: System[Subsystem] = System()
    not_started.add_subsystem(_LowPrioritySubsystem)
    not_started.shutdown(context)
    assert _RecordingSubsystem.events == []
    assert not_started.has_subsystem(_LowPrioritySubsystem) is False
    assert not_started.is_running is False
    assert not_started.is_dispatching is False

    running: System[Subsystem] = System()
    running.add_subsystem(_HighPrioritySubsystem)
    running.add_subsystem(_LowPrioritySubsystem)
    assert running.startup(context) is SystemStatus.CONTINUE
    _RecordingSubsystem.events.clear()
    _RecordingSubsystem.shutdown_errors["high"] = RuntimeError("종료 오류")

    with pytest.raises(RuntimeError, match="종료 오류"):
        running.shutdown(context)

    assert _RecordingSubsystem.events == ["stop:high", "stop:low"]
    assert running.has_subsystem(_LowPrioritySubsystem) is False
    assert running.has_subsystem(_HighPrioritySubsystem) is False
    assert running.is_running is False
    assert running.is_dispatching is False
