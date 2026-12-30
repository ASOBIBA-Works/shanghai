"""활성 창의 키보드·마우스 상태 수집과 입력 액션 평가 기능을 제공합니다."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, override

import glfw

from ..core import AppSubsystem, ConnectionID, SystemStatus
from .display import Display, _glfw_operation
from .display_events import DisplayCloseEvent, DisplayCreateEvent, DisplayFocusEvent
from .display_subsystem import DisplaySubsystem
from .event import Event
from .event_subsystem import EventSubsystem
from .input_action import InputAction
from .input_events import InputScrollEvent
from .input_provider import InputProvider
from .input_states import ButtonCode, KeyCode

if TYPE_CHECKING:
    from glfw import _GLFWwindowPointerT as GLFWWindow

    from ..core import SystemContext


class InputSubsystem(AppSubsystem):
    """활성 창의 입력 상태를 수집하고 등록된 입력 액션을 평가하는 기능을 제공합니다."""

    def __init__(self) -> None:
        """입력을 받을 창과 액션이 없는 상태로 초기화합니다."""
        super().__init__(0)
        self._display_subsystem: DisplaySubsystem | None = None
        self._active_display_id: int | None = None
        self._connections: list[tuple[type[Event], ConnectionID]] = []

        self._actions: dict[str, InputAction] = {}
        self._is_input_enabled: bool = True
        self._needs_input_sync: bool = False

        self._last_mouse_position: tuple[float, float] | None = None
        self._pending_wheel_delta: tuple[float, float] = (0.0, 0.0)
        self._is_cursor_locked: bool = False

    @property
    def is_input_enabled(self) -> bool:
        """입력 수집 여부를 반환합니다."""
        return self._is_input_enabled

    @is_input_enabled.setter
    def is_input_enabled(self, value: bool) -> None:
        if self._is_input_enabled != value:
            self._is_input_enabled = value
            self._needs_input_sync = True

    @property
    def is_cursor_locked(self) -> bool:
        """활성 창에서 커서를 숨기고 창 안에 고정하는지 반환합니다."""
        return self._is_cursor_locked

    @is_cursor_locked.setter
    def is_cursor_locked(self, value: bool) -> None:
        if self._is_cursor_locked == value:
            return

        self._is_cursor_locked = value
        self._apply_cursor_mode(value)

    @property
    def active_display(self) -> Display | None:
        """현재 입력을 받는 창을 반환하며, 없으면 None입니다."""
        if self._display_subsystem is None or self._active_display_id is None:
            return None

        return self._display_subsystem.find_display_by_id(self._active_display_id)

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """앱이 해당 서브시스템을 초기화할 때 호출됩니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태

        Raises:
            RuntimeError: 엔진에 DisplaySubsystem 또는 EventSubsystem이 없는 경우
        """
        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        event_subsystem: EventSubsystem | None = context.engine.get_subsystem(EventSubsystem)
        if display_subsystem is None or event_subsystem is None:
            raise RuntimeError("입력을 받으려면 엔진에 DisplaySubsystem과 EventSubsystem을 추가해야 합니다.")

        self._display_subsystem = display_subsystem
        self._connect_events(event_subsystem)
        return SystemStatus.CONTINUE

    @override
    def on_early_update(self, context: SystemContext) -> SystemStatus:
        """앱의 프레임 갱신이 시작될 때 입력 상태를 수집하고 액션을 평가합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태
        """
        display: Display | None = self.active_display
        if not self._is_input_enabled or display is None or not display.focused:
            self._needs_input_sync = True
            self._clear_mouse_history()
            self._cancel_actions()
            return SystemStatus.CONTINUE

        is_synchronizing: bool = self._needs_input_sync
        if is_synchronizing:
            self._needs_input_sync = False
            self._clear_mouse_history()
            self._cancel_actions()

        provider: InputProvider = self._poll_input(display._native_handle)
        for action in tuple(self._actions.values()):
            if self._actions.get(action.name) is not action:
                continue

            if is_synchronizing:
                action._synchronize(provider)
            else:
                action._evaluate(provider)

        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        """앱이 해당 서브시스템을 종료할 때 이벤트 구독, 커서 및 입력 상태를 정리합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트
        """
        self._disconnect_events(context.engine.get_subsystem(EventSubsystem))
        try:
            self.is_cursor_locked = False
            self._cancel_actions()
        finally:
            self._actions.clear()
            self._active_display_id = None
            self._display_subsystem = None

    def add_action(self, name: str) -> InputAction:
        """지정한 이름의 입력 액션을 등록합니다.

        Args:
            name: 등록할 입력 액션의 이름

        Returns:
            새 입력 액션, 같은 이름이 이미 등록되어 있으면 기존 액션
        """
        action: InputAction | None = self._actions.get(name)
        if action is None:
            action = InputAction(name)
            self._actions[name] = action

        return action

    def remove_action(self, name: str) -> None:
        """지정한 이름의 입력 액션을 취소하고 등록을 해제합니다.

        Args:
            name: 해제할 입력 액션의 이름
        """
        action: InputAction | None = self._actions.pop(name, None)
        if action is not None:
            action._evaluate(InputProvider())

    def find_action_by_name(self, name: str) -> InputAction | None:
        """지정한 이름으로 등록된 입력 액션을 찾습니다.

        Args:
            name: 조회할 입력 액션의 이름

        Returns:
            해당 이름으로 등록된 입력 액션, 없으면 None
        """
        return self._actions.get(name)

    def on_display_create(self, event: DisplayCreateEvent) -> None:
        """창이 생성된 뒤 호출됩니다.

        Args:
            event: 생성된 창의 이벤트 정보
        """
        if self._display_subsystem is None:
            return

        display: Display | None = self._display_subsystem.find_display_by_id(event.display_id)
        if display is None:
            return

        if self.active_display is None or display.focused:
            self._set_active_display(display.id)

    def on_display_close(self, event: DisplayCloseEvent) -> None:
        """창의 닫기 요청을 받았을 때 호출됩니다.

        Args:
            event: 닫기 요청을 받은 창의 이벤트 정보
        """
        if self._active_display_id == event.display_id:
            self._set_active_display(None)

    def on_display_focus(self, event: DisplayFocusEvent) -> None:
        """창의 포커스가 바뀌었을 때 호출됩니다.

        Args:
            event: 포커스가 바뀐 창의 이벤트 정보
        """
        if event.is_focused:
            self._set_active_display(event.display_id)
        elif self._active_display_id == event.display_id:
            self._set_active_display(None)

    def on_input_scroll(self, event: InputScrollEvent) -> None:
        """창에서 마우스 휠을 스크롤했을 때 호출됩니다.

        Args:
            event: 스크롤을 받은 창과 변화량
        """
        if not self._is_input_enabled or self._active_display_id != event.display_id:
            return

        x, y = self._pending_wheel_delta
        self._pending_wheel_delta = (x + event.offset[0], y + event.offset[1])

    def _connect_events(self, event_subsystem: EventSubsystem) -> None:
        self._add_listener(event_subsystem, DisplayCreateEvent, self.on_display_create)
        self._add_listener(event_subsystem, DisplayCloseEvent, self.on_display_close)
        self._add_listener(event_subsystem, DisplayFocusEvent, self.on_display_focus)
        self._add_listener(event_subsystem, InputScrollEvent, self.on_input_scroll)

    def _add_listener[TEvent: Event](
        self, event_subsystem: EventSubsystem, event_type: type[TEvent], callback: Callable[[TEvent], None]
    ) -> None:
        self._connections.append((event_type, event_subsystem.add_listener(event_type, callback)))

    def _disconnect_events(self, event_subsystem: EventSubsystem | None) -> None:
        if event_subsystem is not None:
            for event_type, connection_id in self._connections:
                event_subsystem.remove_listener(event_type, connection_id)

        self._connections.clear()

    def _set_active_display(self, display_id: int | None) -> None:
        if self._active_display_id == display_id:
            return

        if self._is_cursor_locked:
            self._apply_cursor_mode(False)

        self._active_display_id = display_id
        self._needs_input_sync = True
        if self._is_cursor_locked:
            self._apply_cursor_mode(True)

    def _apply_cursor_mode(self, is_locked: bool) -> None:
        self._last_mouse_position = None
        display: Display | None = self.active_display
        if display is None:
            return

        with _glfw_operation("커서 모드 변경"):
            mode: int = glfw.CURSOR_DISABLED if is_locked else glfw.CURSOR_NORMAL
            glfw.set_input_mode(display._native_handle, glfw.CURSOR, mode)

    def _poll_input(self, handle: GLFWWindow) -> InputProvider:
        provider: InputProvider = InputProvider(wheel_delta=self._pending_wheel_delta)
        with _glfw_operation("입력 상태 조회"):
            provider.mouse_position = glfw.get_cursor_pos(handle)
            for key in KeyCode:
                if any(glfw.get_key(handle, code) == glfw.PRESS for code in key.value):
                    provider.keys.add(key)

            for button in ButtonCode:
                if glfw.get_mouse_button(handle, button.bit_length() - 1) == glfw.PRESS:
                    provider.buttons |= button

        if self._last_mouse_position is not None:
            x, y = provider.mouse_position
            last_x, last_y = self._last_mouse_position
            provider.mouse_delta = (x - last_x, y - last_y)

        self._last_mouse_position = provider.mouse_position
        self._pending_wheel_delta = (0.0, 0.0)
        return provider

    def _cancel_actions(self) -> None:
        for action in tuple(self._actions.values()):
            action._evaluate(InputProvider())

    def _clear_mouse_history(self) -> None:
        self._last_mouse_position = None
        self._pending_wheel_delta = (0.0, 0.0)
