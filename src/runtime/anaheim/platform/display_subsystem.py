"""GLFW 초기화와 플랫폼 창 관리 기능을 제공합니다."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count
from typing import TYPE_CHECKING, override

import glfw

from ..core import EngineSubsystem, SystemStatus
from .display import Display, DisplayOptions, DisplayShowMode, _get_glfw_error, _glfw_operation
from .display_events import (
    DisplayCloseEvent,
    DisplayCreateEvent,
    DisplayDestroyEvent,
    DisplayEvent,
    DisplayFocusEvent,
    DisplayMoveEvent,
    DisplayResizeEvent,
)
from .event_subsystem import EventSubsystem
from .input_events import InputScrollEvent

if TYPE_CHECKING:
    # glfw가 공개 타입을 제공하지 않아 스텁의 비공개 별칭을 타입 검사에만 사용합니다.
    from glfw import _GLFWmonitorPointerT as GLFWMonitor
    from glfw import _GLFWvidmodeT as GLFWVideoMode
    from glfw import _GLFWwindowPointerT as GLFWWindow

    from ..core import SystemContext

_DEFAULT_DISPLAY_OPTIONS: DisplayOptions = DisplayOptions()


class DisplaySubsystem(EngineSubsystem):
    """메인 스레드에서 GLFW와 창의 수명을 관리합니다."""

    def __init__(self) -> None:
        super().__init__(10)
        self._windows: dict[int, Display] = {}
        self._display_ids: Iterator[int] = count(1)
        self._context: SystemContext | None = None

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """엔진이 해당 서브시스템을 초기화할 때 호출됩니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            초기화 성공 시 CONTINUE

        Raises:
            RuntimeError: GLFW 초기화에 실패한 경우
        """
        if not glfw.init():
            raise RuntimeError(f"GLFW 초기화에 실패했습니다. {_get_glfw_error()}")

        self._context = context
        return SystemStatus.CONTINUE

    @override
    def on_post_tick(self, context: SystemContext) -> SystemStatus:
        """닫기 요청을 받은 창을 정리하고 모든 창이 닫히면 종료 상태를 반환합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            닫기 요청으로 모든 창이 제거되었으면 SUCCESS, 아니면 CONTINUE
        """
        close_ids: tuple[int, ...] = tuple(
            display_id for display_id, window in self._windows.items() if window.should_close
        )
        for display_id in close_ids:
            self.destroy_display(display_id)

        if close_ids and not self._windows:
            return SystemStatus.SUCCESS

        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        """엔진이 해당 서브시스템을 정리할 때 관리 중인 창과 GLFW를 종료합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트
        """
        try:
            for display_id in tuple(self._windows):
                self.destroy_display(display_id)
            glfw.terminate()
        finally:
            self._context = None

    def create_display(self, options: DisplayOptions = _DEFAULT_DISPLAY_OPTIONS) -> Display:
        """지정한 옵션으로 창을 생성하고 등록합니다.

        Args:
            options: 창 생성 옵션

        Returns:
            새로 등록한 창

        Raises:
            RuntimeError: 창 생성, 배치 또는 표시에 실패한 경우
            ValueError: 창 크기가 허용 범위를 벗어나거나 제목에 널 문자가 포함된 경우
        """
        if not (0 < options.width <= Display.MAX_WINDOW_SIZE and 0 < options.height <= Display.MAX_WINDOW_SIZE):
            raise ValueError("창 너비와 높이는 양의 32비트 정수 범위에 있어야 합니다.")

        if "\0" in options.caption:
            raise ValueError("창 제목에는 널 문자를 사용할 수 없습니다.")

        glfw.default_window_hints()
        glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.AUTO_ICONIFY, glfw.FALSE)
        glfw.window_hint(glfw.RESIZABLE, int(options.resizable))
        glfw.window_hint(glfw.DECORATED, int(options.bordered))
        glfw.window_hint(glfw.FLOATING, int(options.always_on_top))

        handle: GLFWWindow = glfw.create_window(options.width, options.height, options.caption, None, None)
        if not handle:
            raise RuntimeError(f"GLFW 창 생성에 실패했습니다. {_get_glfw_error()}")

        window: Display = Display(next(self._display_ids), handle)
        self._windows[window.id] = window
        _push_event(self._context, DisplayCreateEvent(display_id=window.id))
        event_subsystem: EventSubsystem | None = _find_event_subsystem(self._context)
        try:
            if event_subsystem is not None:
                _connect_callbacks(window, handle, event_subsystem)

            if options.position is not None:
                window.position = options.position

            self._apply_show_mode(handle, options.show_mode)
        except BaseException:
            self.destroy_display(window)
            raise

        return window

    @property
    def displays(self) -> tuple[Display, ...]:
        """등록된 창을 등록 순서대로 반환합니다."""
        return tuple(self._windows.values())

    @property
    def display_count(self) -> int:
        """등록된 창 수를 반환합니다."""
        return len(self._windows)

    def get_display(self, index: int) -> Display | None:
        """등록 순서에 따른 인덱스로 창을 조회합니다.

        Args:
            index: 조회할 등록 순서 인덱스

        Returns:
            해당 위치의 창, 범위를 벗어나면 None
        """
        windows: tuple[Display, ...] = self.displays
        if not 0 <= index < len(windows):
            return None

        return windows[index]

    def is_display_valid(self, display: Display | int) -> bool:
        """창 객체 또는 식별자가 현재 등록되어 있는지 확인합니다.

        Args:
            display: 등록 여부를 확인할 창 객체 또는 식별자

        Returns:
            현재 등록되어 있으면 True, 아니면 False
        """
        if isinstance(display, Display):
            return self.find_display_by_id(display.id) is display

        return self.find_display_by_id(display) is not None

    def find_display_by_id(self, display_id: int) -> Display | None:
        """지정한 식별자로 등록된 창을 찾습니다.

        Args:
            display_id: 조회할 창 식별자

        Returns:
            해당 식별자로 등록된 창, 없으면 None
        """
        return self._windows.get(display_id)

    def destroy_display(self, display: Display | int) -> bool:
        """지정한 창을 닫고 등록을 해제합니다.

        Args:
            display: 닫을 창 객체 또는 식별자

        Returns:
            등록된 창을 닫았으면 True, 해당 창이 없으면 False
        """
        display_id: int = display.id if isinstance(display, Display) else display
        window: Display | None = self._windows.get(display_id)
        if window is None or (isinstance(display, Display) and window is not display):
            return False

        try:
            window._close()
        finally:
            del self._windows[display_id]

        _push_event(self._context, DisplayDestroyEvent(display_id=display_id))
        return True

    def _apply_show_mode(self, handle: GLFWWindow, show_mode: DisplayShowMode) -> None:
        if show_mode is DisplayShowMode.HIDDEN:
            return

        with _glfw_operation("창 표시"):
            glfw.show_window(handle)

        match show_mode:
            case DisplayShowMode.MINIMIZED:
                with _glfw_operation("창 최소화"):
                    glfw.iconify_window(handle)
            case DisplayShowMode.MAXIMIZED:
                with _glfw_operation("창 최대화"):
                    glfw.maximize_window(handle)
            case DisplayShowMode.FULLSCREEN:
                with _glfw_operation("창 전체 화면 전환"):
                    self._enter_fullscreen(handle)

    def _enter_fullscreen(self, handle: GLFWWindow) -> None:
        monitor: GLFWMonitor = glfw.get_primary_monitor()
        if not monitor:
            raise RuntimeError("전체 화면으로 표시할 모니터를 찾지 못했습니다.")

        mode: GLFWVideoMode = glfw.get_video_mode(monitor)
        glfw.set_window_monitor(handle, monitor, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate)


def _connect_callbacks(window: Display, handle: GLFWWindow, event_subsystem: EventSubsystem) -> None:
    display_id: int = window.id

    def on_close(_: GLFWWindow) -> None:
        window.should_close = True
        event_subsystem.push_event(DisplayCloseEvent(display_id=display_id))

    def on_focus(_: GLFWWindow, focused: int) -> None:
        event_subsystem.push_event(DisplayFocusEvent(display_id=display_id, is_focused=bool(focused)))

    def on_move(_: GLFWWindow, x: int, y: int) -> None:
        event_subsystem.push_event(DisplayMoveEvent(display_id=display_id, position=(x, y)))

    def on_resize(_: GLFWWindow, width: int, height: int) -> None:
        event_subsystem.push_event(DisplayResizeEvent(display_id=display_id, client_size=(width, height)))

    def on_scroll(_: GLFWWindow, x: float, y: float) -> None:
        event_subsystem.push_event(InputScrollEvent(display_id=display_id, offset=(x, y)))

    glfw.set_window_close_callback(handle, on_close)
    glfw.set_window_focus_callback(handle, on_focus)
    glfw.set_window_pos_callback(handle, on_move)
    glfw.set_window_size_callback(handle, on_resize)
    glfw.set_scroll_callback(handle, on_scroll)


def _find_event_subsystem(context: SystemContext | None) -> EventSubsystem | None:
    if context is None:
        return None

    return context.engine.get_subsystem(EventSubsystem)


def _push_event(context: SystemContext | None, event: DisplayEvent) -> None:
    event_subsystem: EventSubsystem | None = _find_event_subsystem(context)
    if event_subsystem is not None:
        event_subsystem.push_event(event)
