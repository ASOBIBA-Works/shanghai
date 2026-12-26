"""창 생성 옵션과 초기 표시 상태를 정의합니다."""

from dataclasses import dataclass
from enum import Enum, auto


class DisplayShowMode(Enum):
    """창의 초기 표시 상태를 정의합니다."""

    NORMAL = auto()
    """창을 일반 상태로 표시함을 의미합니다."""

    HIDDEN = auto()
    """창을 숨긴 상태로 생성함을 의미합니다."""

    MINIMIZED = auto()
    """창을 최소화 상태로 표시함을 의미합니다."""

    MAXIMIZED = auto()
    """창을 최대화 상태로 표시함을 의미합니다."""

    FULLSCREEN = auto()
    """창을 전체 화면 상태로 표시함을 의미합니다."""


@dataclass(frozen=True, slots=True)
class DisplayOptions:
    """창 생성 옵션을 정의합니다."""

    caption: str = "anaheim"
    """창 제목."""

    width: int = 1280
    """초기 클라이언트 영역 너비."""

    height: int = 720
    """초기 클라이언트 영역 높이."""

    resizable: bool = True
    """사용자의 창 크기 조절 허용 여부."""

    position: tuple[int, int] | None = None
    """초기 위치, 미지정 시 운영체제가 배치."""

    bordered: bool = True
    """창 테두리와 제목 표시줄의 사용 여부."""

    always_on_top: bool = False
    """창을 다른 일반 창 위에 유지할지 여부."""

    show_mode: DisplayShowMode = DisplayShowMode.NORMAL
    """초기 표시 상태."""
