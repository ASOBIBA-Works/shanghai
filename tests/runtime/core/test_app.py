"""App과 AppSubsystem의 등록 및 프레임 갱신 순서를 검증합니다."""

from __future__ import annotations

from typing import Any, cast, override

import pytest

from shanghai.core import App, AppSubsystem, Engine, EngineSubsystem, SystemContext, SystemStatus


class _DefaultAppSubsystem(AppSubsystem):
    """기본 콜백 반환값을 확인하는 앱 서브시스템."""

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        return None


class _DummyEngineSubsystem(EngineSubsystem):
    """잘못된 타입 등록 검증용 엔진 서브시스템."""

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        return None


class _RecordingAppSubsystem(AppSubsystem):
    """갱신 단계 호출 순서와 중단 상태를 기록하는 앱 서브시스템."""

    events: list[str] = []
    stop_at: tuple[str, str] | None = None
    stop_status: SystemStatus = SystemStatus.SUCCESS

    def __init__(self, label: str, priority: int) -> None:
        super().__init__(priority)
        self.label: str = label

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        return None

    @override
    def on_early_update(self, context: SystemContext) -> SystemStatus:
        return self._record("early")

    @override
    def on_fixed_update(self, context: SystemContext) -> SystemStatus:
        return self._record("fixed")

    @override
    def on_update(self, context: SystemContext) -> SystemStatus:
        return self._record("update")

    @override
    def on_late_update(self, context: SystemContext) -> SystemStatus:
        return self._record("late")

    def _record(self, phase: str) -> SystemStatus:
        self.events.append(f"{phase}:{self.label}")
        if self.stop_at == (phase, self.label):
            return self.stop_status

        return SystemStatus.CONTINUE


class _EarlyAppSubsystem(_RecordingAppSubsystem):
    """우선순위가 높은(값이 작은) 테스트용 앱 서브시스템."""

    def __init__(self) -> None:
        super().__init__("first", 0)


class _LateAppSubsystem(_RecordingAppSubsystem):
    """우선순위가 낮은(값이 큰) 테스트용 앱 서브시스템."""

    def __init__(self) -> None:
        super().__init__("second", 5)


@pytest.fixture(autouse=True)
def _reset_events() -> None:
    """테스트마다 기록 상태를 초기화합니다."""
    _RecordingAppSubsystem.events = []
    _RecordingAppSubsystem.stop_at = None
    _RecordingAppSubsystem.stop_status = SystemStatus.SUCCESS


@pytest.fixture
def context() -> SystemContext:
    """테스트용 실행 컨텍스트를 생성합니다."""
    return SystemContext(Engine(), App())


def test_app_subsystem_default_callbacks_return_continue(context: SystemContext) -> None:
    """AppSubsystem의 기본 갱신 콜백이 모두 CONTINUE를 반환하는지 검증합니다."""
    sub: _DefaultAppSubsystem = _DefaultAppSubsystem()
    assert sub.on_early_update(context) is SystemStatus.CONTINUE
    assert sub.on_fixed_update(context) is SystemStatus.CONTINUE
    assert sub.on_update(context) is SystemStatus.CONTINUE
    assert sub.on_late_update(context) is SystemStatus.CONTINUE


def test_app_add_and_get_subsystem() -> None:
    """App의 타입 안전 등록·조회와 잘못된 타입 거부를 검증합니다."""
    app: App = App()
    assert app.get_subsystem(_DefaultAppSubsystem) is None

    sub: _DefaultAppSubsystem = app.add_subsystem(_DefaultAppSubsystem)
    assert isinstance(sub, _DefaultAppSubsystem)
    assert app.get_subsystem(_DefaultAppSubsystem) is sub

    with pytest.raises(TypeError):
        app.add_subsystem(cast(Any, _DummyEngineSubsystem))


def test_app_routine_requires_startup(context: SystemContext) -> None:
    """시작하지 않은 App에서 routine을 호출하면 RuntimeError가 발생하는지 검증합니다."""
    app: App = App()
    with pytest.raises(RuntimeError):
        app.routine(context)


def test_app_routine_runs_four_phases_in_priority_order(context: SystemContext) -> None:
    """App.routine이 네 단계를 우선순위 순서대로 실행하는지 검증합니다."""
    app: App = App()
    app.add_subsystem(_LateAppSubsystem)
    app.add_subsystem(_EarlyAppSubsystem)
    assert app.startup(context) is SystemStatus.CONTINUE

    status: SystemStatus = app.routine(context)
    assert status is SystemStatus.CONTINUE
    assert _RecordingAppSubsystem.events == [
        "early:first",
        "early:second",
        "fixed:first",
        "fixed:second",
        "update:first",
        "update:second",
        "late:first",
        "late:second",
    ]


@pytest.mark.parametrize(
    ("stop_at", "expected_events"),
    [
        (("early", "first"), ["early:first"]),
        (
            ("fixed", "second"),
            ["early:first", "early:second", "fixed:first", "fixed:second"],
        ),
        (
            ("update", "first"),
            ["early:first", "early:second", "fixed:first", "fixed:second", "update:first"],
        ),
        (
            ("late", "first"),
            [
                "early:first",
                "early:second",
                "fixed:first",
                "fixed:second",
                "update:first",
                "update:second",
                "late:first",
            ],
        ),
    ],
)
def test_app_routine_stops_immediately_on_non_continue(
    context: SystemContext,
    stop_at: tuple[str, str],
    expected_events: list[str],
) -> None:
    """각 갱신 단계에서 비-CONTINUE 반환 시 즉시 중단하는지 검증합니다."""
    app: App = App()
    app.add_subsystem(_EarlyAppSubsystem)
    app.add_subsystem(_LateAppSubsystem)
    assert app.startup(context) is SystemStatus.CONTINUE

    _RecordingAppSubsystem.stop_at = stop_at
    _RecordingAppSubsystem.stop_status = SystemStatus.FAILURE

    status: SystemStatus = app.routine(context)
    assert status is SystemStatus.FAILURE
    assert _RecordingAppSubsystem.events == expected_events
