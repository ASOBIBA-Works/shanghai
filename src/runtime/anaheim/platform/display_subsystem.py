"""SDL 비디오 초기화와 플랫폼 창 관리 기능을 제공합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .._dependencies._sdl3_helpers import _get_sdl_error
from ..core import EngineSubsystem, SystemStatus
from .display import Display
from .display_events import DisplayCreateEvent, DisplayDestroyEvent, DisplayEvent
from .display_options import DisplayOptions, DisplayShowMode

if TYPE_CHECKING:
    from ..core import SystemContext

_DEFAULT_DISPLAY_OPTIONS: DisplayOptions = DisplayOptions()


class DisplaySubsystem(EngineSubsystem):
    """메인 스레드에서 SDL 비디오와 창의 수명을 관리합니다."""

    def __init__(self) -> None:
        super().__init__(10)
        self._windows: dict[int, Display] = {}
        self._context: SystemContext | None = None

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """엔진이 해당 서브시스템을 초기화할 때 호출됩니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            초기화 성공 시 CONTINUE

        Raises:
            RuntimeError: SDL 초기화에 실패한 경우
        """
        if not SDL.InitSubSystem(SDL.INIT_VIDEO):
            raise RuntimeError(f"SDL 비디오 초기화에 실패했습니다. {_get_sdl_error()}")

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
        """엔진이 해당 서브시스템을 정리할 때 관리 중인 창과 SDL 비디오를 종료합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트
        """
        try:
            for display_id in tuple(self._windows):
                self.destroy_display(display_id)
            SDL.QuitSubSystem(SDL.INIT_VIDEO)
        finally:
            self._context = None

    def create_display(self, options: DisplayOptions = _DEFAULT_DISPLAY_OPTIONS) -> Display:
        """지정한 옵션으로 창을 생성하고 등록합니다.

        Args:
            options: 창 생성 옵션

        Returns:
            새로 등록한 창

        Raises:
            RuntimeError: SDL 창 생성에 실패한 경우
            ValueError: 창 크기가 허용 범위를 벗어나거나 제목에 널 문자가 포함된 경우
        """
        if not (0 < options.width <= Display.MAX_WINDOW_SIZE and 0 < options.height <= Display.MAX_WINDOW_SIZE):
            raise ValueError("창 너비와 높이는 양의 32비트 정수 범위에 있어야 합니다.")

        if "\0" in options.caption:
            raise ValueError("창 제목에는 널 문자를 사용할 수 없습니다.")

        flags: int = SDL.WINDOW_HIDDEN
        if options.resizable:
            flags |= SDL.WINDOW_RESIZABLE
        if not options.bordered:
            flags |= SDL.WINDOW_BORDERLESS
        if options.always_on_top:
            flags |= SDL.WINDOW_ALWAYS_ON_TOP

        title: bytes = options.caption.encode("utf-8")
        handle: SDL.Window | None = SDL.CreateWindow(title, options.width, options.height, flags)
        if not handle:
            raise RuntimeError(f"SDL 창 생성에 실패했습니다. {_get_sdl_error()}")

        try:
            window: Display = Display(handle)
        except BaseException:
            SDL.DestroyWindow(handle)
            raise

        display_id: int = window.id
        try:
            if options.position is not None:
                window.position = options.position

            if options.show_mode is not DisplayShowMode.HIDDEN and not SDL.ShowWindow(handle):
                raise RuntimeError(f"창 표시에 실패했습니다. {_get_sdl_error()}")

            match options.show_mode:
                case DisplayShowMode.MINIMIZED:
                    if not SDL.MinimizeWindow(handle):
                        raise RuntimeError(f"창 최소화에 실패했습니다. {_get_sdl_error()}")
                case DisplayShowMode.MAXIMIZED:
                    if not SDL.MaximizeWindow(handle):
                        raise RuntimeError(f"창 최대화에 실패했습니다. {_get_sdl_error()}")
                case DisplayShowMode.FULLSCREEN:
                    if not SDL.SetWindowFullscreen(handle, True):
                        raise RuntimeError(f"창 전체 화면 전환에 실패했습니다. {_get_sdl_error()}")
        except BaseException:
            window._close()
            raise

        self._windows[display_id] = window
        self._push_event(DisplayCreateEvent(display_id=display_id))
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

        self._push_event(DisplayDestroyEvent(display_id=display_id))
        return True

    def _push_event(self, event: DisplayEvent) -> None:
        if self._context is None:
            return

        # display_subsystem과 event_subsystem 간 순환 임포트를 피하기 위해 지연 임포트합니다.
        from .event_subsystem import EventSubsystem

        event_subsystem: EventSubsystem | None = self._context.engine.get_subsystem(EventSubsystem)
        if event_subsystem is not None:
            event_subsystem.push_event(event)
