"""플랫폼 이벤트 형식과 지연 큐잉 및 타입별 리스너 전달 기능을 제공합니다."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast, override

import glfw

from ..core import ConnectionID, EngineSubsystem, Signal, SystemStatus

if TYPE_CHECKING:
    from ..core import SystemContext


@dataclass(frozen=True, slots=True)
class DisplayCreateEvent:
    """창이 생성되었을 때 전달하는 이벤트 정보를 정의합니다."""

    display_id: int
    """생성된 창 식별자."""


@dataclass(frozen=True, slots=True)
class DisplayCloseEvent:
    """창 닫기가 요청되었을 때 전달하는 이벤트 정보를 정의합니다."""

    display_id: int
    """닫기가 요청된 창 식별자."""


@dataclass(frozen=True, slots=True)
class DisplayDestroyEvent:
    """창이 파괴되었을 때 전달하는 이벤트 정보를 정의합니다."""

    display_id: int
    """파괴된 창 식별자."""


@dataclass(frozen=True, slots=True)
class DisplayFocusEvent:
    """창의 입력 포커스 상태 변경 이벤트 정보를 정의합니다."""

    display_id: int
    """포커스 상태가 변경된 창 식별자."""

    is_focused: bool
    """변경 후 입력 포커스 상태."""


@dataclass(frozen=True, slots=True)
class DisplayMoveEvent:
    """창 위치 이동 이벤트 정보를 정의합니다."""

    display_id: int
    """위치가 변경된 창 식별자."""

    position: tuple[int, int]
    """이동 후 화면 좌표."""


@dataclass(frozen=True, slots=True)
class DisplayResizeEvent:
    """창의 클라이언트 영역 크기 변경 이벤트 정보를 정의합니다."""

    display_id: int
    """크기가 변경된 창 식별자."""

    client_size: tuple[int, int]
    """변경 후 클라이언트 영역 크기."""


type DisplayEvent = (
    DisplayCreateEvent
    | DisplayCloseEvent
    | DisplayDestroyEvent
    | DisplayFocusEvent
    | DisplayMoveEvent
    | DisplayResizeEvent
)


@dataclass(frozen=True, slots=True)
class InputScrollEvent:
    """마우스 휠 스크롤 이벤트 정보를 정의합니다."""

    display_id: int
    """스크롤을 받은 창 식별자."""

    offset: tuple[float, float]
    """가로와 세로 스크롤 변화량."""


type InputEvent = InputScrollEvent
"""입력과 관련된 이벤트 타입."""


type Event = DisplayEvent | InputEvent
"""플랫폼 이벤트 서브시스템이 전달하는 공용 이벤트 타입."""


_SUPPORTED_EVENT_TYPES: Final[tuple[type[Event], ...]] = (
    DisplayCreateEvent,
    DisplayCloseEvent,
    DisplayDestroyEvent,
    DisplayFocusEvent,
    DisplayMoveEvent,
    DisplayResizeEvent,
    InputScrollEvent,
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
        """프레임의 엔진 처리 시작 시 플랫폼 이벤트를 폴링합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태

        Note:
            폴링 중 발생한 창 이벤트는 각 창에 연결된 콜백을 거쳐 지연 큐에 추가됩니다.
        """
        glfw.poll_events()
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
