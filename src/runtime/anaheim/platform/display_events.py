"""창의 생명주기 및 상태 변경 이벤트를 정의합니다."""

from dataclasses import dataclass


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
