"""플랫폼 이벤트 폴링, 지연 큐잉 및 타입별 리스너 전달 기능을 제공합니다."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Final, cast, override

from .._dependencies import SDL
from .._dependencies._sdl3_helpers import _to_int
from ..core import ConnectionID, EngineSubsystem, Signal, SystemStatus
from .display import Display
from .display_events import (
    DisplayCloseEvent,
    DisplayCreateEvent,
    DisplayDestroyEvent,
    DisplayFocusEvent,
    DisplayMoveEvent,
    DisplayResizeEvent,
)
from .display_subsystem import DisplaySubsystem
from .event import Event

if TYPE_CHECKING:
    from ..core import SystemContext

_SUPPORTED_EVENT_TYPES: Final[tuple[type[Event], ...]] = (
    DisplayCreateEvent,
    DisplayCloseEvent,
    DisplayDestroyEvent,
    DisplayFocusEvent,
    DisplayMoveEvent,
    DisplayResizeEvent,
)


class EventSubsystem(EngineSubsystem):
    """플랫폼 이벤트 폴링과 지연 이벤트의 큐잉 및 타입별 리스너 전달 기능을 제공합니다."""

    def __init__(self) -> None:
        super().__init__(0)
        self._listeners: dict[type[Event], Signal[Event]] = {
            event_type: Signal() for event_type in _SUPPORTED_EVENT_TYPES
        }
        self._write_buffer: list[Event] = []
        self._read_buffer: list[Event] = []

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """엔진이 해당 서브시스템을 초기화할 때 호출됩니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태
        """
        return SystemStatus.CONTINUE

    @override
    def on_pre_tick(self, context: SystemContext) -> SystemStatus:
        """프레임의 엔진 처리 시작 시 SDL 이벤트를 폴링해 내부 이벤트로 변환합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            종료 이벤트를 받으면 SUCCESS, 아니면 CONTINUE
        """
        event: SDL.Event = SDL.CreateEvent()
        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)

        while SDL.PollEvent(event):
            event_type: int = _to_int(event.type)
            if event_type == SDL.EVENT_QUIT:
                return SystemStatus.SUCCESS

            if not (SDL.EVENT_WINDOW_FIRST <= event_type <= SDL.EVENT_WINDOW_LAST):
                continue

            self._handle_window_event(event_type, event.window, display_subsystem)

        return SystemStatus.CONTINUE

    @override
    def on_tick(self, context: SystemContext) -> SystemStatus:
        """이전 단계까지 쌓인 지연 이벤트를 현재 틱의 리스너에 전달합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태
        """
        self._read_buffer, self._write_buffer = self._write_buffer, self._read_buffer
        try:
            for event in self._read_buffer:
                self.dispatch_event(event)
        finally:
            self._read_buffer.clear()

        return SystemStatus.CONTINUE

    @override
    def on_post_tick(self, context: SystemContext) -> SystemStatus:
        """앱의 프레임 갱신이 끝난 뒤 호출됩니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태
        """
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        """엔진이 해당 서브시스템을 종료할 때 대기 중인 이벤트와 리스너를 모두 정리합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트
        """
        self._write_buffer.clear()
        self._read_buffer.clear()
        for signal in self._listeners.values():
            signal.clear()

    def push_event(self, event: Event) -> None:
        """이벤트를 지연 큐에 추가합니다.

        Args:
            event: 지연 전달할 이벤트 페이로드

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우

        Note:
            전달 도중 추가된 이벤트는 다음 틱에서 처리합니다.
        """
        self._get_signal(type(event))
        self._write_buffer.append(event)

    def dispatch_event(self, event: Event) -> None:
        """이벤트를 큐에 넣지 않고 해당 타입의 리스너에 즉시 전달합니다.

        Args:
            event: 즉시 전달할 이벤트 페이로드

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우
        """
        signal: Signal[Event] = self._get_signal(type(event))
        signal.emit(event)

    def add_listener[TEvent: Event](
        self,
        event_type: type[TEvent],
        callback: Callable[[TEvent], None],
    ) -> ConnectionID:
        """지정한 이벤트 타입이 전달될 때 호출할 리스너를 등록합니다.

        Args:
            event_type: 구독할 이벤트 타입
            callback: 해당 이벤트를 받았을 때 호출할 콜백

        Returns:
            등록한 리스너 연결 식별자

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우
        """
        signal: Signal[Event] = self._get_signal(event_type)
        # event_type 키와 dispatch_event의 type(event) 조회가 런타임에 1:1로 대응하므로 안전합니다.
        return signal.connect(cast(Callable[[Event], None], callback))

    def remove_listener[TEvent: Event](self, event_type: type[TEvent], connection_id: ConnectionID) -> None:
        """지정한 이벤트 타입에 등록된 리스너의 연결을 해제합니다.

        Args:
            event_type: 등록 시 사용한 이벤트 타입
            connection_id: 해제할 연결 식별자

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우
        """
        signal: Signal[Event] = self._get_signal(event_type)
        signal.disconnect(connection_id)

    def _get_signal(self, event_type: type[Event]) -> Signal[Event]:
        signal: Signal[Event] | None = self._listeners.get(event_type)
        if signal is None:
            raise TypeError(f"지원하지 않는 이벤트 타입입니다: {event_type.__name__}")

        return signal

    def _handle_window_event(
        self,
        event_type: int,
        window_event: SDL.WindowEvent,
        display_subsystem: DisplaySubsystem | None,
    ) -> None:
        display_id: int = _to_int(window_event.windowID)
        if event_type == SDL.EVENT_WINDOW_CLOSE_REQUESTED:
            if display_subsystem is not None:
                window: Display | None = display_subsystem.find_display_by_id(display_id)
                if window is not None:
                    window.should_close = True

            self.push_event(DisplayCloseEvent(display_id=display_id))
            return

        if event_type == SDL.EVENT_WINDOW_FOCUS_GAINED:
            self.push_event(DisplayFocusEvent(display_id=display_id, is_focused=True))
            return

        if event_type == SDL.EVENT_WINDOW_FOCUS_LOST:
            self.push_event(DisplayFocusEvent(display_id=display_id, is_focused=False))
            return

        if event_type == SDL.EVENT_WINDOW_MOVED:
            self.push_event(DisplayMoveEvent(display_id=display_id, position=(window_event.data1, window_event.data2)))
            return

        if event_type == SDL.EVENT_WINDOW_RESIZED:
            self.push_event(
                DisplayResizeEvent(display_id=display_id, client_size=(window_event.data1, window_event.data2))
            )
