"""이벤트 서브시스템에서 지원하는 공용 이벤트 형식을 정의합니다."""

from .display_events import DisplayEvent
from .input_events import InputEvent

type Event = DisplayEvent | InputEvent
"""플랫폼 이벤트 서브시스템이 전달하는 공용 이벤트 타입."""
