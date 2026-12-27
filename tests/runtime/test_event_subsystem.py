"""EventSubsystem의 리스너 관리, 더블 버퍼링, SDL 이벤트 폴링 및 창 이벤트 연동을 검증합니다."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from anaheim.core import App, ConnectionID, Engine, SystemContext, SystemStatus
from anaheim.platform import (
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
)
from anaheim.platform import event_subsystem as event_subsystem_module

from .conftest import MockCDataInt, MockSDL


@dataclass(slots=True)
class MockWindowEvent:
    """모의 SDL 창 이벤트 구조체."""

    windowID: int | MockCDataInt = 0
    """이벤트 대상 창 식별자."""

    data1: int = 0
    """첫 번째 이벤트 데이터."""

    data2: int = 0
    """두 번째 이벤트 데이터."""


@dataclass(slots=True)
class MockEvent:
    """모의 SDL 이벤트 구조체."""

    type: int | MockCDataInt = 0
    """이벤트 타입 코드."""

    window: MockWindowEvent = field(default_factory=MockWindowEvent)
    """창 이벤트 페이로드."""


class MockEventSDL:
    """EventSubsystem 단위 테스트용 모의 SDL3 이벤트 바인딩."""

    EVENT_QUIT: int = 0x100
    EVENT_WINDOW_FIRST: int = 0x200
    EVENT_WINDOW_MOVED: int = 0x204
    EVENT_WINDOW_RESIZED: int = 0x205
    EVENT_WINDOW_FOCUS_GAINED: int = 0x20C
    EVENT_WINDOW_FOCUS_LOST: int = 0x20D
    EVENT_WINDOW_CLOSE_REQUESTED: int = 0x210
    EVENT_WINDOW_LAST: int = 0x2FF

    def __init__(self) -> None:
        self.events: list[MockEvent] = []

    def CreateEvent(self) -> MockEvent:
        """빈 모의 이벤트 버퍼를 생성합니다."""
        return MockEvent()

    def PollEvent(self, event: MockEvent) -> bool:
        """큐에서 다음 이벤트를 꺼내 버퍼에 채웁니다."""
        if not self.events:
            return False

        next_event: MockEvent = self.events.pop(0)
        event.type = next_event.type
        event.window = next_event.window
        return True


class _UnsupportedEvent:
    """지원하지 않는 임의 이벤트 타입."""


@pytest.fixture
def mock_event_sdl(monkeypatch: pytest.MonkeyPatch) -> MockEventSDL:
    """EventSubsystem의 SDL 참조를 모의 이벤트 바인딩으로 교체합니다."""
    sdl: MockEventSDL = MockEventSDL()
    monkeypatch.setattr(event_subsystem_module, "SDL", sdl)
    return sdl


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


def test_on_pre_tick_returns_success_on_quit_event(mock_event_sdl: MockEventSDL, context: SystemContext) -> None:
    """EVENT_QUIT 수신 시 on_pre_tick이 SystemStatus.SUCCESS를 반환하는지 검증합니다."""
    subsystem: EventSubsystem = EventSubsystem()
    mock_event_sdl.events.append(MockEvent(type=MockCDataInt(mock_event_sdl.EVENT_QUIT)))

    assert subsystem.on_pre_tick(context) is SystemStatus.SUCCESS


def test_on_pre_tick_translates_window_events_and_sets_should_close(
    mock_sdl: MockSDL,
    mock_event_sdl: MockEventSDL,
) -> None:
    """SDL 창 이벤트가 내부 이벤트로 변환되고 닫기 요청 시 should_close가 설정되는지 검증합니다."""
    engine: Engine = Engine()
    event_subsystem: EventSubsystem = engine.add_subsystem(EventSubsystem)
    display_subsystem: DisplaySubsystem = engine.add_subsystem(DisplaySubsystem)
    context: SystemContext = SystemContext(engine, App())

    window: Display = display_subsystem.create_display(DisplayOptions(show_mode=DisplayShowMode.HIDDEN))
    received: list[object] = []
    for event_type in (
        DisplayCloseEvent,
        DisplayFocusEvent,
        DisplayMoveEvent,
        DisplayResizeEvent,
    ):
        event_subsystem.add_listener(event_type, received.append)

    mock_event_sdl.events.extend(
        [
            MockEvent(type=0x999),
            MockEvent(type=mock_event_sdl.EVENT_WINDOW_FIRST + 1, window=MockWindowEvent(windowID=window.id)),
            MockEvent(
                type=mock_event_sdl.EVENT_WINDOW_MOVED,
                window=MockWindowEvent(windowID=MockCDataInt(window.id), data1=12, data2=34),
            ),
            MockEvent(
                type=mock_event_sdl.EVENT_WINDOW_RESIZED,
                window=MockWindowEvent(windowID=window.id, data1=800, data2=600),
            ),
            MockEvent(type=mock_event_sdl.EVENT_WINDOW_FOCUS_GAINED, window=MockWindowEvent(windowID=window.id)),
            MockEvent(type=mock_event_sdl.EVENT_WINDOW_FOCUS_LOST, window=MockWindowEvent(windowID=window.id)),
            MockEvent(type=mock_event_sdl.EVENT_WINDOW_CLOSE_REQUESTED, window=MockWindowEvent(windowID=window.id)),
            MockEvent(type=mock_event_sdl.EVENT_WINDOW_CLOSE_REQUESTED, window=MockWindowEvent(windowID=999)),
        ]
    )

    assert event_subsystem.on_pre_tick(context) is SystemStatus.CONTINUE
    assert window.should_close is True

    assert event_subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert received == [
        DisplayMoveEvent(display_id=window.id, position=(12, 34)),
        DisplayResizeEvent(display_id=window.id, client_size=(800, 600)),
        DisplayFocusEvent(display_id=window.id, is_focused=True),
        DisplayFocusEvent(display_id=window.id, is_focused=False),
        DisplayCloseEvent(display_id=window.id),
        DisplayCloseEvent(display_id=999),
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


def test_display_subsystem_emits_create_and_destroy_events(mock_sdl: MockSDL) -> None:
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
