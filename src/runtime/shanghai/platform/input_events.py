"""이벤트 서브시스템으로 전달되는 입력 이벤트 형식을 정의합니다."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InputScrollEvent:
    """마우스 휠 스크롤 이벤트 정보를 정의합니다."""

    display_id: int
    """스크롤을 받은 창 식별자."""

    offset: tuple[float, float]
    """가로와 세로 스크롤 변화량."""


type InputEvent = InputScrollEvent
"""입력과 관련된 이벤트 타입."""
