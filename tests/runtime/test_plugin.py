"""플러그인의 서브시스템 등록·제거와 이벤트 연결을 검증합니다."""

from __future__ import annotations

import pytest

from shanghai.core import App, Engine, SystemContext
from shanghai.graphics import GraphicsPlugin, RenderSubsystem
from shanghai.platform import (
    DisplayCloseEvent,
    DisplayCreateEvent,
    DisplayFocusEvent,
    DisplaySubsystem,
    Event,
    EventSubsystem,
    InputScrollEvent,
    InputSubsystem,
    PlatformPlugin,
)

_EVENTS: tuple[Event, ...] = (
    DisplayCreateEvent(display_id=1),
    DisplayCloseEvent(display_id=1),
    DisplayFocusEvent(display_id=1, is_focused=True),
    InputScrollEvent(display_id=1, offset=(0.0, 1.0)),
)
"""플러그인이 연결하는 이벤트의 종류별 예시."""


@pytest.fixture
def context() -> SystemContext:
    """서브시스템이 등록되지 않은 컨텍스트를 제공합니다."""
    return SystemContext(Engine(), App())


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """이벤트 핸들러를 호출 기록용 대역으로 바꾸고 그 기록을 제공합니다."""
    records: list[str] = []
    handlers: tuple[tuple[type, str], ...] = (
        (InputSubsystem, "on_display_create"),
        (InputSubsystem, "on_display_close"),
        (InputSubsystem, "on_display_focus"),
        (InputSubsystem, "on_input_scroll"),
        (RenderSubsystem, "on_display_create"),
        (RenderSubsystem, "on_display_close"),
    )
    for owner, method in handlers:
        name: str = f"{owner.__name__}.{method}"
        monkeypatch.setattr(owner, method, lambda subsystem, event, name=name: records.append(name))

    return records


def _dispatch_all(context: SystemContext) -> None:
    events: EventSubsystem | None = context.engine.get_subsystem(EventSubsystem)
    assert events is not None
    for event in _EVENTS:
        events.dispatch_event(event)


def test_platform_plugin_registers_and_removes_subsystems(context: SystemContext) -> None:
    """플랫폼 서브시스템을 엔진과 앱에 등록하고 모두 제거하는지 검증합니다."""
    plugin: PlatformPlugin = PlatformPlugin()
    plugin.on_install(context)
    assert context.engine.has_subsystem(EventSubsystem)
    assert context.engine.has_subsystem(DisplaySubsystem)
    assert context.app.has_subsystem(InputSubsystem)
    assert not context.engine.has_subsystem(RenderSubsystem)

    plugin.on_uninstall(context)
    assert not context.engine.has_subsystem(EventSubsystem)
    assert not context.engine.has_subsystem(DisplaySubsystem)
    assert not context.app.has_subsystem(InputSubsystem)


def test_repeated_install_connects_each_listener_once(context: SystemContext, calls: list[str]) -> None:
    """플러그인을 겹쳐 설치해도 이벤트마다 핸들러가 한 번씩만 호출되는지 검증합니다."""
    PlatformPlugin().on_install(context)
    GraphicsPlugin().on_install(context)
    GraphicsPlugin().on_install(context)

    _dispatch_all(context)
    assert calls == [
        "InputSubsystem.on_display_create",
        "RenderSubsystem.on_display_create",
        "InputSubsystem.on_display_close",
        "RenderSubsystem.on_display_close",
        "InputSubsystem.on_display_focus",
        "InputSubsystem.on_input_scroll",
    ]


def test_graphics_plugin_uninstall_keeps_platform(context: SystemContext, calls: list[str]) -> None:
    """렌더 서브시스템과 그 연결만 제거하고 플랫폼은 유지하는지 검증합니다."""
    plugin: GraphicsPlugin = GraphicsPlugin()
    plugin.on_install(context)
    assert context.engine.has_subsystem(RenderSubsystem)

    plugin.on_uninstall(context)
    assert not context.engine.has_subsystem(RenderSubsystem)
    assert context.engine.has_subsystem(EventSubsystem)
    assert context.engine.has_subsystem(DisplaySubsystem)
    assert context.app.has_subsystem(InputSubsystem)

    _dispatch_all(context)
    assert calls == [
        "InputSubsystem.on_display_create",
        "InputSubsystem.on_display_close",
        "InputSubsystem.on_display_focus",
        "InputSubsystem.on_input_scroll",
    ]
