"""플랫폼 이벤트 폴링, 지연 큐잉 및 타입별 리스너 전달 기능을 제공합니다."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, override

from .._dependencies import SDL
from ..core import EngineSubsystem, SystemStatus
from .display import Display, _to_int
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

type ListenerId = int
"""등록된 이벤트 리스너를 구분하는 식별자 타입."""

_SUPPORTED_EVENT_TYPES: Final[tuple[type[Event], ...]] = (
    DisplayCreateEvent,
    DisplayCloseEvent,
    DisplayDestroyEvent,
    DisplayFocusEvent,
    DisplayMoveEvent,
    DisplayResizeEvent,
)


@dataclass(slots=True)
class _Subscription[TEvent: Event]:
    """등록된 리스너의 식별자, 콜백 및 연결 상태를 정의합니다."""

    id: ListenerId
    """등록된 리스너를 해제할 때 사용하는 식별자."""

    callback: Callable[[TEvent], None]
    """브로드캐스트 시 호출할 리스너 콜백."""

    is_connected: bool = True
    """리스너의 활성 연결 여부."""


class _Delegate[TEvent: Event]:
    """리스너 식별자 기반의 콜백 등록과 안전한 브로드캐스트 기능을 제공합니다."""

    def __init__(self) -> None:
        self._subscriptions: list[_Subscription[TEvent]] = []
        self._next_listener_id: ListenerId = 1

    def add_listener(self, callback: Callable[[TEvent], None]) -> ListenerId:
        """지정한 콜백을 리스너로 등록합니다.

        Args:
            callback: 브로드캐스트 시 호출할 콜백

        Returns:
            등록한 리스너를 해제할 때 사용할 식별자
        """
        listener_id: ListenerId = self._next_listener_id
        self._next_listener_id += 1
        self._subscriptions.append(_Subscription(id=listener_id, callback=callback))
        return listener_id

    def remove_listener(self, listener_id: ListenerId) -> None:
        """지정한 식별자의 리스너 등록을 해제합니다.

        Args:
            listener_id: 해제할 리스너 식별자
        """
        for index, subscription in enumerate(self._subscriptions):
            if subscription.id != listener_id:
                continue

            subscription.is_connected = False
            self._subscriptions.pop(index)
            return

    def broadcast(self, event: TEvent) -> None:
        """등록된 모든 활성 리스너에 이벤트를 전달합니다.

        Args:
            event: 전달할 이벤트 페이로드

        Note:
            호출 도중 리스너가 추가되거나 해제되어도 현재 순회는 안전하게 유지됩니다.
        """
        snapshot: tuple[_Subscription[TEvent], ...] = tuple(self._subscriptions)
        for subscription in snapshot:
            if subscription.is_connected:
                subscription.callback(event)

    def clear(self) -> None:
        """등록된 모든 리스너를 비활성화하고 제거합니다."""
        for subscription in self._subscriptions:
            subscription.is_connected = False

        self._subscriptions.clear()


class EventSubsystem(EngineSubsystem):
    """플랫폼 이벤트 폴링과 지연 이벤트의 큐잉 및 타입별 리스너 전달 기능을 제공합니다."""

    def __init__(self) -> None:
        super().__init__(0)
        # 서로 다른 이벤트 타입의 _Delegate를 단일 매핑에 보관하기 위해 Any를 사용합니다.
        self._listeners: dict[type[Event], _Delegate[Any]] = {
            event_type: _Delegate() for event_type in _SUPPORTED_EVENT_TYPES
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
        for delegate in self._listeners.values():
            delegate.clear()

    def push_event(self, event: Event) -> None:
        """이벤트를 지연 큐에 추가합니다.

        Args:
            event: 지연 전달할 이벤트 페이로드

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우

        Note:
            전달 도중 추가된 이벤트는 다음 틱에서 처리합니다.
        """
        self._get_delegate(type(event))
        self._write_buffer.append(event)

    def dispatch_event(self, event: Event) -> None:
        """이벤트를 큐에 넣지 않고 해당 타입의 리스너에 즉시 전달합니다.

        Args:
            event: 즉시 전달할 이벤트 페이로드

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우
        """
        delegate: _Delegate[Any] = self._get_delegate(type(event))
        delegate.broadcast(event)

    def add_listener[TEvent: Event](
        self,
        event_type: type[TEvent],
        callback: Callable[[TEvent], None],
    ) -> ListenerId:
        """지정한 이벤트 타입이 전달될 때 호출할 리스너를 등록합니다.

        Args:
            event_type: 구독할 이벤트 타입
            callback: 해당 이벤트를 받았을 때 호출할 콜백

        Returns:
            등록한 리스너 식별자

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우
        """
        delegate: _Delegate[Any] = self._get_delegate(event_type)
        return delegate.add_listener(callback)

    def remove_listener[TEvent: Event](self, event_type: type[TEvent], listener_id: ListenerId) -> None:
        """지정한 이벤트 타입에 등록된 리스너의 연결을 해제합니다.

        Args:
            event_type: 등록 시 사용한 이벤트 타입
            listener_id: 해제할 리스너 식별자

        Raises:
            TypeError: 지원하지 않는 이벤트 타입인 경우
        """
        delegate: _Delegate[Any] = self._get_delegate(event_type)
        delegate.remove_listener(listener_id)

    def _get_delegate(self, event_type: type[Event]) -> _Delegate[Any]:
        delegate: _Delegate[Any] | None = self._listeners.get(event_type)
        if delegate is None:
            raise TypeError(f"지원하지 않는 이벤트 타입입니다: {event_type.__name__}")

        return delegate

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
