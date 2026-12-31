"""
플랫폼 서브시스템을 설치하고 이벤트를 연결하는 플러그인을 제공합니다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from ..core import Plugin
from .display_events import DisplayCloseEvent, DisplayCreateEvent, DisplayFocusEvent
from .display_subsystem import DisplaySubsystem
from .event_subsystem import EventSubsystem
from .input_events import InputScrollEvent
from .input_subsystem import InputSubsystem

if TYPE_CHECKING:
    from ..core import SystemContext


class PlatformPlugin(Plugin):
    """이벤트, 디스플레이, 입력 서브시스템의 등록과 이벤트 연결 기능을 제공합니다."""

    @override
    def on_install(self, context: SystemContext) -> None:
        """플랫폼 서브시스템을 등록하고 창·입력 이벤트를 연결합니다.

        Args:
            context: 서브시스템을 등록할 엔진과 앱을 담은 컨텍스트
        """
        event_subsystem: EventSubsystem = context.engine.add_subsystem(EventSubsystem)
        context.engine.add_subsystem(DisplaySubsystem)

        # 다른 플러그인이 다시 설치해도 리스너가 중복 연결되지 않게 합니다.
        if context.app.has_subsystem(InputSubsystem):
            return

        input_subsystem: InputSubsystem = context.app.add_subsystem(InputSubsystem)
        event_subsystem.add_listener(DisplayCreateEvent, input_subsystem.on_display_create)
        event_subsystem.add_listener(DisplayCloseEvent, input_subsystem.on_display_close)
        event_subsystem.add_listener(DisplayFocusEvent, input_subsystem.on_display_focus)
        event_subsystem.add_listener(InputScrollEvent, input_subsystem.on_input_scroll)

    @override
    def on_uninstall(self, context: SystemContext) -> None:
        """플랫폼 서브시스템을 엔진과 앱에서 제거합니다.

        Args:
            context: 서브시스템을 제거할 엔진과 앱을 담은 컨텍스트

        Note:
            플랫폼 서브시스템에 의존하는 다른 플러그인을 먼저 제거해야 합니다.
        """
        context.app.remove_subsystem(InputSubsystem)
        context.engine.remove_subsystem(DisplaySubsystem)
        context.engine.remove_subsystem(EventSubsystem)
