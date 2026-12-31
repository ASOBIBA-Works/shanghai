"""
그래픽스 서브시스템을 설치하고 창 이벤트를 연결하는 플러그인을 제공합니다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from ..core import Plugin
from ..platform import DisplayCloseEvent, DisplayCreateEvent, EventSubsystem, PlatformPlugin
from .render_subsystem import RenderSubsystem

if TYPE_CHECKING:
    from ..core import ConnectionID, SystemContext
    from ..platform import Event


class GraphicsPlugin(Plugin):
    """렌더링에 필요한 서브시스템의 등록과 이벤트 연결 기능을 제공합니다."""

    def __init__(self) -> None:
        """연결한 이벤트 리스너가 없는 상태로 초기화합니다."""
        self._connections: list[tuple[type[Event], ConnectionID]] = []

    @override
    def on_install(self, context: SystemContext) -> None:
        """플랫폼 플러그인을 설치하고 렌더 서브시스템을 등록해 창 이벤트를 연결합니다.

        Args:
            context: 서브시스템을 등록할 엔진과 앱을 담은 컨텍스트
        """
        PlatformPlugin().on_install(context)
        if context.engine.has_subsystem(RenderSubsystem):
            return

        event_subsystem: EventSubsystem = context.engine.add_subsystem(EventSubsystem)
        render_subsystem: RenderSubsystem = context.engine.add_subsystem(RenderSubsystem)
        self._connections = [
            (DisplayCreateEvent, event_subsystem.add_listener(DisplayCreateEvent, render_subsystem.on_display_create)),
            (DisplayCloseEvent, event_subsystem.add_listener(DisplayCloseEvent, render_subsystem.on_display_close)),
        ]

    @override
    def on_uninstall(self, context: SystemContext) -> None:
        """창 이벤트 연결을 해제하고 렌더 서브시스템을 엔진에서 제거합니다.

        Args:
            context: 서브시스템을 제거할 엔진과 앱을 담은 컨텍스트

        Note:
            함께 설치한 플랫폼 서브시스템은 다른 곳에서 사용할 수 있어 유지합니다.
        """
        event_subsystem: EventSubsystem | None = context.engine.get_subsystem(EventSubsystem)
        if event_subsystem is not None:
            for event_type, connection_id in self._connections:
                event_subsystem.remove_listener(event_type, connection_id)

        self._connections.clear()
        context.engine.remove_subsystem(RenderSubsystem)
