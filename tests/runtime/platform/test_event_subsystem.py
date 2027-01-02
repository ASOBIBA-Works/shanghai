"""EventSubsystem의 리스너 관리, 더블 버퍼링, GLFW 이벤트 폴링 및 창 이벤트 연동을 검증합니다."""

from __future__ import annotations

from typing import Any, cast

import pytest

from shanghai.core import App, ConnectionID, Engine, SystemContext, SystemStatus
from shanghai.platform import (
    Display,
    DisplayCloseEvent,
    DisplayCreateEvent,
    DisplayDestroyEvent,
    DisplayFocusEvent,
    DisplayMoveEvent,
    DisplayOptions,
    DisplayResizeEvent,
    DisplayShowMode,
    DisplaySubsystem,
    EventSubsystem,
    InputScrollEvent,
)

from ..conftest import MockGLFW


class _UnsupportedEvent:
    """지원하지 않는 임의 이벤트 타입."""


@pytest.fixture
def context() -> SystemContext:
    """테스트용 실행 컨텍스트를 생성합니다."""
    return SystemContext(Engine(), App())


def test_default_priority_and_lifecycle_noop_statuses(context: SystemContext) -> None:
    """기본 우선순위(0)와 on_startup/on_post_tick의 CONTINUE 반환을 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    assert subsystem.priority == 0
    assert subsystem.on_startup(context) is SystemStatus.CONTINUE
    assert subsystem.on_post_tick(context) is SystemStatus.CONTINUE


def test_add_dispatch_and_remove_listener() -> None:
    """리스너 등록, 단조 증가 ID, 즉시 전달 및 해제 동작을 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    received: list[int] = []

    first_id: ConnectionID = subsystem.add_listener(DisplayCreateEvent, lambda event: received.append(event.display_id))
    second_id: ConnectionID = subsystem.add_listener(
        DisplayCreateEvent, lambda event: received.append(event.display_id)
    )
    assert second_id > first_id

    subsystem.dispatch_event(DisplayCreateEvent(display_id=7))
    assert received == [7, 7]

    subsystem.remove_listener(DisplayCreateEvent, first_id)
    subsystem.remove_listener(DisplayCreateEvent, 999)
    subsystem.dispatch_event(DisplayCreateEvent(display_id=8))
    assert received == [7, 7, 8]


def test_broadcast_is_safe_during_mutation() -> None:
    """전달 도중 리스너 추가·해제·자기 해제가 발생해도 안전하게 순회하는지 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    log: list[str] = []
    listener_ids: dict[str, ConnectionID] = {}

    def first_listener(event: DisplayCreateEvent) -> None:
        log.append(f"first:{event.display_id}")
        subsystem.remove_listener(DisplayCreateEvent, listener_ids["first"])
        subsystem.remove_listener(DisplayCreateEvent, listener_ids["second"])
        subsystem.add_listener(DisplayCreateEvent, lambda next_event: log.append(f"added:{next_event.display_id}"))

    def second_listener(event: DisplayCreateEvent) -> None:
        log.append(f"second:{event.display_id}")

    listener_ids["first"] = subsystem.add_listener(DisplayCreateEvent, first_listener)
    listener_ids["second"] = subsystem.add_listener(DisplayCreateEvent, second_listener)

    subsystem.dispatch_event(DisplayCreateEvent(display_id=1))
    assert log == ["first:1"]

    subsystem.dispatch_event(DisplayCreateEvent(display_id=2))
    assert log == ["first:1", "added:2"]


def test_push_event_and_on_tick_double_buffering(context: SystemContext) -> None:
    """push_event로 쌓인 이벤트가 on_tick에서 전달되고 재진입 이벤트는 다음 틱에 처리되는지 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    received: list[int] = []

    def listener(event: DisplayCreateEvent) -> None:
        received.append(event.display_id)
        if event.display_id == 1:
            subsystem.push_event(DisplayCreateEvent(display_id=2))

    subsystem.add_listener(DisplayCreateEvent, listener)
    subsystem.push_event(DisplayCreateEvent(display_id=1))
    assert received == []

    assert subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert received == [1]

    assert subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert received == [1, 2]


def test_on_tick_clears_read_buffer_even_on_listener_error(context: SystemContext) -> None:
    """리스너에서 예외가 발생해도 현재 틱 버퍼가 비워져 다음 틱에 재전달되지 않는지 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    attempts: int = 0

    def failing_listener(event: DisplayCreateEvent) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("리스너 오류")

    subsystem.add_listener(DisplayCreateEvent, failing_listener)
    subsystem.push_event(DisplayCreateEvent(display_id=1))

    with pytest.raises(RuntimeError, match="리스너 오류"):
        subsystem.on_tick(context)

    assert subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert attempts == 1


def test_window_callbacks_are_not_connected_without_event_subsystem(mock_glfw: MockGLFW) -> None:
    """EventSubsystem이 없으면 창 콜백을 연결하지 않고 창을 생성·종료하는지 검증합니다."""
    engine: Engine = Engine()
    display_subsystem: DisplaySubsystem = engine.add_subsystem(DisplaySubsystem)
    context: SystemContext = SystemContext(engine, App())
    assert engine.startup(context) is SystemStatus.CONTINUE

    display_subsystem.create_display()
    (window,) = mock_glfw.windows.values()
    assert window.callbacks == {}

    engine.shutdown(context)
    assert mock_glfw.windows == {}


def test_on_pre_tick_translates_window_events_and_sets_should_close(mock_glfw: MockGLFW) -> None:
    """GLFW 창 콜백이 내부 이벤트로 변환되고 닫기 요청 시 should_close가 설정되는지 검증합니다."""
    engine: Engine = Engine()
    event_subsystem: EventSubsystem = engine.add_subsystem(EventSubsystem)
    display_subsystem: DisplaySubsystem = engine.add_subsystem(DisplaySubsystem)
    context: SystemContext = SystemContext(engine, App())
    assert engine.startup(context) is SystemStatus.CONTINUE

    window: Display = display_subsystem.create_display(DisplayOptions(show_mode=DisplayShowMode.HIDDEN))
    other: Display = display_subsystem.create_display(DisplayOptions(show_mode=DisplayShowMode.HIDDEN))
    received: list[object] = []
    for event_type in (
        DisplayCloseEvent,
        DisplayFocusEvent,
        DisplayMoveEvent,
        DisplayResizeEvent,
        InputScrollEvent,
    ):
        event_subsystem.add_listener(event_type, received.append)

    handle: object = next(iter(mock_glfw.windows))
    mock_glfw.emit(handle, "pos", 12, 34)
    mock_glfw.emit(handle, "size", 800, 600)
    mock_glfw.emit(handle, "focus", 1)
    mock_glfw.emit(handle, "focus", 0)
    mock_glfw.emit(handle, "scroll", 0.5, -1.0)
    mock_glfw.emit(handle, "close")

    assert event_subsystem.on_pre_tick(context) is SystemStatus.CONTINUE
    assert window.should_close is True
    assert other.should_close is False
    assert received == []

    assert event_subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert received == [
        DisplayMoveEvent(display_id=window.id, position=(12, 34)),
        DisplayResizeEvent(display_id=window.id, client_size=(800, 600)),
        DisplayFocusEvent(display_id=window.id, is_focused=True),
        DisplayFocusEvent(display_id=window.id, is_focused=False),
        InputScrollEvent(display_id=window.id, offset=(0.5, -1.0)),
        DisplayCloseEvent(display_id=window.id),
    ]


def test_on_shutdown_clears_buffered_events_and_listeners(context: SystemContext) -> None:
    """on_shutdown이 버퍼와 등록된 리스너를 모두 비우는지 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    received: list[object] = []
    subsystem.add_listener(DisplayCreateEvent, received.append)
    subsystem.push_event(DisplayCreateEvent(display_id=1))

    subsystem.on_shutdown(context)
    subsystem.on_tick(context)
    subsystem.dispatch_event(DisplayCreateEvent(display_id=2))
    assert received == []


def test_unsupported_event_type_raises_type_error() -> None:
    """지원하지 않는 이벤트 타입 전달 시 TypeError를 발생시키는지 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    unsupported_event: Any = _UnsupportedEvent()
    unsupported_type: Any = _UnsupportedEvent

    with pytest.raises(TypeError, match="지원하지 않는 이벤트 타입"):
        subsystem.push_event(unsupported_event)

    with pytest.raises(TypeError, match="지원하지 않는 이벤트 타입"):
        subsystem.dispatch_event(unsupported_event)

    with pytest.raises(TypeError, match="지원하지 않는 이벤트 타입"):
        subsystem.add_listener(unsupported_type, lambda event: None)

    with pytest.raises(TypeError, match="지원하지 않는 이벤트 타입"):
        subsystem.remove_listener(unsupported_type, 1)


def test_display_subsystem_emits_create_and_destroy_events(mock_glfw: MockGLFW) -> None:
    """DisplaySubsystem 연동 시 창 생성·파괴 이벤트가 EventSubsystem으로 전달되는지 검증합니다."""
    engine: Engine = Engine()
    app: App = App()
    context: SystemContext = SystemContext(engine, app)
    event_subsystem: EventSubsystem = engine.add_subsystem(EventSubsystem)
    display_subsystem: DisplaySubsystem = engine.add_subsystem(DisplaySubsystem)

    received: list[object] = []
    event_subsystem.add_listener(DisplayCreateEvent, received.append)
    event_subsystem.add_listener(DisplayDestroyEvent, received.append)

    assert engine.startup(context) is SystemStatus.CONTINUE
    window: Display = display_subsystem.create_display(DisplayOptions(show_mode=DisplayShowMode.HIDDEN))
    assert display_subsystem.destroy_display(window) is True

    assert event_subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert received == [
        DisplayCreateEvent(display_id=window.id),
        DisplayDestroyEvent(display_id=window.id),
    ]

    engine.shutdown(context)
    # 종료 이후에는 컨텍스트 참조가 해제되어 창 생성·파괴 이벤트가 발행되지 않습니다.
    assert cast(Any, display_subsystem)._context is None
    display_subsystem.create_display(DisplayOptions(show_mode=DisplayShowMode.HIDDEN))
    event_subsystem.on_tick(context)
    assert received == [
        DisplayCreateEvent(display_id=window.id),
        DisplayDestroyEvent(display_id=window.id),
    ]
