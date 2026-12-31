"""Engine과 EngineSubsystem의 프레임 및 전체 실행 생명주기를 검증합니다."""

from __future__ import annotations

from typing import Any, cast, override

import pytest

from shanghai.core import App, AppSubsystem, Engine, EngineSubsystem, SystemContext, SystemStatus


class _DefaultEngineSubsystem(EngineSubsystem):
    """기본 콜백 반환값을 확인하는 엔진 서브시스템."""

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        return None


class _DummyAppSubsystem(AppSubsystem):
    """잘못된 타입 등록 검증용 앱 서브시스템."""

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        return None


class _TraceEngineSubsystem(EngineSubsystem):
    """엔진 생명주기와 컨텍스트를 기록하는 테스트용 엔진 서브시스템."""

    events: list[str] = []
    seen_contexts: list[SystemContext] = []
    startup_status: SystemStatus = SystemStatus.CONTINUE
    stop_phase: str | None = None
    stop_status: SystemStatus = SystemStatus.SUCCESS
    ticks_before_stop: int | None = None
    raise_in_phase: str | None = None
    _tick_count: int = 0

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        self.events.append("engine:start")
        self.seen_contexts.append(context)
        return self.startup_status

    @override
    def on_pre_tick(self, context: SystemContext) -> SystemStatus:
        return self._record("engine:pre_tick")

    @override
    def on_tick(self, context: SystemContext) -> SystemStatus:
        type(self)._tick_count += 1
        status: SystemStatus = self._record("engine:tick")
        if self.ticks_before_stop is not None and self._tick_count >= self.ticks_before_stop:
            return self.stop_status

        return status

    @override
    def on_post_tick(self, context: SystemContext) -> SystemStatus:
        return self._record("engine:post_tick")

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        self.events.append("engine:stop")

    def _record(self, phase: str) -> SystemStatus:
        self.events.append(phase)
        if self.raise_in_phase == phase:
            raise RuntimeError(f"{phase} 예외")

        if self.stop_phase == phase:
            return self.stop_status

        return SystemStatus.CONTINUE


class _TraceAppSubsystem(AppSubsystem):
    """앱 생명주기와 컨텍스트를 기록하는 테스트용 앱 서브시스템."""

    events: list[str] = []
    seen_contexts: list[SystemContext] = []
    startup_status: SystemStatus = SystemStatus.CONTINUE
    update_status: SystemStatus = SystemStatus.CONTINUE

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        self.events.append("app:start")
        self.seen_contexts.append(context)
        return self.startup_status

    @override
    def on_update(self, context: SystemContext) -> SystemStatus:
        self.events.append("app:update")
        return self.update_status

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        self.events.append("app:stop")


@pytest.fixture(autouse=True)
def _reset_trace() -> None:
    """테스트마다 추적 상태를 초기화합니다."""
    _TraceEngineSubsystem.events = []
    _TraceEngineSubsystem.seen_contexts = []
    _TraceEngineSubsystem.startup_status = SystemStatus.CONTINUE
    _TraceEngineSubsystem.stop_phase = None
    _TraceEngineSubsystem.stop_status = SystemStatus.SUCCESS
    _TraceEngineSubsystem.ticks_before_stop = None
    _TraceEngineSubsystem.raise_in_phase = None
    _TraceEngineSubsystem._tick_count = 0

    _TraceAppSubsystem.events = []
    _TraceAppSubsystem.seen_contexts = []
    _TraceAppSubsystem.startup_status = SystemStatus.CONTINUE
    _TraceAppSubsystem.update_status = SystemStatus.CONTINUE


def test_engine_subsystem_default_callbacks_return_continue() -> None:
    """EngineSubsystem의 기본 틱 콜백이 모두 CONTINUE를 반환하는지 검증합니다."""
    context: SystemContext = SystemContext(Engine(), App())
    sub: _DefaultEngineSubsystem = _DefaultEngineSubsystem()
    assert sub.on_pre_tick(context) is SystemStatus.CONTINUE
    assert sub.on_tick(context) is SystemStatus.CONTINUE
    assert sub.on_post_tick(context) is SystemStatus.CONTINUE


def test_engine_add_and_get_subsystem() -> None:
    """Engine의 타입 안전 등록·조회와 잘못된 타입 거부를 검증합니다."""
    engine: Engine = Engine()
    assert engine.get_subsystem(_DefaultEngineSubsystem) is None

    sub: _DefaultEngineSubsystem = engine.add_subsystem(_DefaultEngineSubsystem)
    assert isinstance(sub, _DefaultEngineSubsystem)
    assert engine.get_subsystem(_DefaultEngineSubsystem) is sub

    with pytest.raises(TypeError):
        engine.add_subsystem(cast(Any, _DummyAppSubsystem))


def test_engine_routine_guards() -> None:
    """Engine.routine의 미시작, 다른 엔진 컨텍스트, 재진입 가드를 검증합니다."""
    engine: Engine = Engine()
    other_engine: Engine = Engine()
    app: App = App()

    with pytest.raises(RuntimeError):
        engine.routine(SystemContext(engine, app))

    assert engine.startup(SystemContext(engine, app)) is SystemStatus.CONTINUE
    assert app.startup(SystemContext(engine, app)) is SystemStatus.CONTINUE

    with pytest.raises(RuntimeError):
        engine.routine(SystemContext(other_engine, app))

    class _ReentrantEngineSubsystem(EngineSubsystem):
        @override
        def on_startup(self, context: SystemContext) -> SystemStatus:
            return SystemStatus.CONTINUE

        @override
        def on_pre_tick(self, context: SystemContext) -> SystemStatus:
            with pytest.raises(RuntimeError):
                context.engine.routine(context)

            return SystemStatus.SUCCESS

        @override
        def on_shutdown(self, context: SystemContext) -> None:
            return None

    reentrant: Engine = Engine()
    reentrant.add_subsystem(_ReentrantEngineSubsystem)
    assert reentrant.run(App()) == SystemStatus.SUCCESS.value


def test_engine_routine_order_and_early_stop() -> None:
    """Engine.routine의 단계 순서와 각 단계 조기 중단을 검증합니다."""
    shared_events: list[str] = []
    _TraceEngineSubsystem.events = shared_events
    _TraceAppSubsystem.events = shared_events

    engine: Engine = Engine()
    app: App = App()
    engine.add_subsystem(_TraceEngineSubsystem)
    app.add_subsystem(_TraceAppSubsystem)
    context: SystemContext = SystemContext(engine, app)

    assert engine.startup(context) is SystemStatus.CONTINUE
    assert app.startup(context) is SystemStatus.CONTINUE
    shared_events.clear()

    assert engine.routine(context) is SystemStatus.CONTINUE
    assert shared_events == ["engine:pre_tick", "engine:tick", "app:update", "engine:post_tick"]

    for phase, expected in [
        ("engine:pre_tick", ["engine:pre_tick"]),
        ("engine:tick", ["engine:pre_tick", "engine:tick"]),
        ("engine:post_tick", ["engine:pre_tick", "engine:tick", "app:update", "engine:post_tick"]),
    ]:
        shared_events.clear()
        _TraceEngineSubsystem.stop_phase = phase
        _TraceEngineSubsystem.stop_status = SystemStatus.FAILURE
        assert engine.routine(context) is SystemStatus.FAILURE
        assert shared_events == expected

    shared_events.clear()
    _TraceEngineSubsystem.stop_phase = None
    _TraceAppSubsystem.update_status = SystemStatus.SUCCESS
    assert engine.routine(context) is SystemStatus.SUCCESS
    assert shared_events == ["engine:pre_tick", "engine:tick", "app:update"]


def test_engine_run_rejects_running_or_dispatching_systems() -> None:
    """엔진 또는 앱이 이미 실행 중이거나 콜백 처리 중이면 run이 실패하는지 검증합니다."""
    running_engine: Engine = Engine()
    idle_app: App = App()
    assert running_engine.startup(SystemContext(running_engine, idle_app)) is SystemStatus.CONTINUE
    with pytest.raises(RuntimeError):
        running_engine.run(idle_app)

    idle_engine: Engine = Engine()
    running_app: App = App()
    assert running_app.startup(SystemContext(idle_engine, running_app)) is SystemStatus.CONTINUE
    with pytest.raises(RuntimeError):
        idle_engine.run(running_app)

    class _RunFromEngineCallback(EngineSubsystem):
        @override
        def on_startup(self, context: SystemContext) -> SystemStatus:
            with pytest.raises(RuntimeError):
                context.engine.run(context.app)

            return SystemStatus.SUCCESS

        @override
        def on_shutdown(self, context: SystemContext) -> None:
            return None

    class _RunFromAppCallback(AppSubsystem):
        @override
        def on_startup(self, context: SystemContext) -> SystemStatus:
            with pytest.raises(RuntimeError):
                context.engine.run(context.app)

            return SystemStatus.SUCCESS

        @override
        def on_shutdown(self, context: SystemContext) -> None:
            return None

    engine_reentrant: Engine = Engine()
    engine_reentrant.add_subsystem(_RunFromEngineCallback)
    assert engine_reentrant.run(App()) == SystemStatus.SUCCESS.value

    app_reentrant: App = App()
    app_reentrant.add_subsystem(_RunFromAppCallback)
    assert Engine().run(app_reentrant) == SystemStatus.SUCCESS.value


@pytest.mark.parametrize("exit_status", [SystemStatus.SUCCESS, SystemStatus.FAILURE])
def test_engine_run_stops_when_engine_startup_returns_non_continue(exit_status: SystemStatus) -> None:
    """엔진 startup이 비-CONTINUE를 반환하면 앱을 시작하지 않고 종료하는지 검증합니다."""
    shared_events: list[str] = []
    _TraceEngineSubsystem.events = shared_events
    _TraceAppSubsystem.events = shared_events
    _TraceEngineSubsystem.startup_status = exit_status

    engine: Engine = Engine()
    app: App = App()
    engine.add_subsystem(_TraceEngineSubsystem)
    app.add_subsystem(_TraceAppSubsystem)

    code: int = engine.run(app)
    assert code == exit_status.value
    assert shared_events == ["engine:start", "engine:stop"]
    assert engine.is_running is False
    assert app.is_running is False


@pytest.mark.parametrize("exit_status", [SystemStatus.SUCCESS, SystemStatus.FAILURE])
def test_engine_run_stops_when_app_startup_returns_non_continue(exit_status: SystemStatus) -> None:
    """앱 startup이 비-CONTINUE를 반환하면 역순 종료 후 종료 코드를 반환하는지 검증합니다."""
    shared_events: list[str] = []
    _TraceEngineSubsystem.events = shared_events
    _TraceAppSubsystem.events = shared_events
    _TraceAppSubsystem.startup_status = exit_status

    engine: Engine = Engine()
    app: App = App()
    engine.add_subsystem(_TraceEngineSubsystem)
    app.add_subsystem(_TraceAppSubsystem)

    code: int = engine.run(app)
    assert code == exit_status.value
    assert shared_events == ["engine:start", "app:start", "app:stop", "engine:stop"]
    assert engine.is_running is False
    assert app.is_running is False


def test_engine_run_executes_multiple_frames_and_passes_context() -> None:
    """여러 프레임 실행 후 정상 종료, 역순 정리, 컨텍스트 일치 여부를 검증합니다."""
    shared_events: list[str] = []
    _TraceEngineSubsystem.events = shared_events
    _TraceAppSubsystem.events = shared_events
    _TraceEngineSubsystem.ticks_before_stop = 2
    _TraceEngineSubsystem.stop_status = SystemStatus.SUCCESS

    engine: Engine = Engine()
    app: App = App()
    engine.add_subsystem(_TraceEngineSubsystem)
    app.add_subsystem(_TraceAppSubsystem)

    code: int = engine.run(app)
    assert code == SystemStatus.SUCCESS.value
    assert shared_events == [
        "engine:start",
        "app:start",
        "engine:pre_tick",
        "engine:tick",
        "app:update",
        "engine:post_tick",
        "engine:pre_tick",
        "engine:tick",
        "app:stop",
        "engine:stop",
    ]
    assert engine.is_running is False
    assert app.is_running is False
    assert _TraceEngineSubsystem.seen_contexts[0].engine is engine
    assert _TraceEngineSubsystem.seen_contexts[0].app is app
    assert _TraceAppSubsystem.seen_contexts[0] is _TraceEngineSubsystem.seen_contexts[0]


def test_engine_run_shuts_down_in_reverse_when_routine_raises() -> None:
    """프레임 실행 중 예외 발생 시 앱과 엔진을 역순으로 종료하는지 검증합니다."""
    shared_events: list[str] = []
    _TraceEngineSubsystem.events = shared_events
    _TraceAppSubsystem.events = shared_events
    _TraceEngineSubsystem.raise_in_phase = "engine:post_tick"

    engine: Engine = Engine()
    app: App = App()
    engine.add_subsystem(_TraceEngineSubsystem)
    app.add_subsystem(_TraceAppSubsystem)

    with pytest.raises(RuntimeError, match="engine:post_tick 예외"):
        engine.run(app)

    assert shared_events == [
        "engine:start",
        "app:start",
        "engine:pre_tick",
        "engine:tick",
        "app:update",
        "engine:post_tick",
        "app:stop",
        "engine:stop",
    ]
    assert engine.is_running is False
    assert app.is_running is False
