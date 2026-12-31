"""입력 상태, 입력 액션 및 InputSubsystem의 창 연동을 검증합니다."""

from __future__ import annotations

from dataclasses import dataclass

import glfw
import pytest

from shanghai.core import App, Engine, SystemContext, SystemStatus
from shanghai.platform import (
    ButtonCode,
    Display,
    DisplaySubsystem,
    EventSubsystem,
    InputAction,
    InputActionContext,
    InputPhase,
    InputSubsystem,
    KeyCode,
    MouseValue,
)
from shanghai.platform.input_states import InputValue

from .conftest import MockGLFW, MockWindowState


@dataclass(slots=True)
class _InputFixture:
    """시작된 엔진과 입력 서브시스템을 묶습니다."""

    glfw: MockGLFW
    context: SystemContext
    displays: DisplaySubsystem
    input: InputSubsystem

    def open_window(self, *, focused: bool = True) -> tuple[Display, object, MockWindowState]:
        display: Display = self.displays.create_display()
        handle, state = list(self.glfw.windows.items())[-1]
        state.attributes[glfw.FOCUSED] = int(focused)
        return display, handle, state

    def focus(self, handle: object, focused: bool) -> None:
        self.glfw.windows[handle].attributes[glfw.FOCUSED] = int(focused)
        self.glfw.emit(handle, "focus", int(focused))

    def tick(self) -> None:
        assert self.context.engine.routine(self.context) is SystemStatus.CONTINUE


@pytest.fixture
def fixture(mock_glfw: MockGLFW) -> _InputFixture:
    """창, 이벤트, 입력 서브시스템을 추가하고 시작한 엔진을 제공합니다."""
    context: SystemContext = SystemContext(Engine(), App())
    displays: DisplaySubsystem = context.engine.add_subsystem(DisplaySubsystem)
    context.engine.add_subsystem(EventSubsystem)
    input_subsystem: InputSubsystem = context.app.add_subsystem(InputSubsystem)
    assert context.engine.startup(context) is SystemStatus.CONTINUE
    assert context.app.startup(context) is SystemStatus.CONTINUE
    return _InputFixture(mock_glfw, context, displays, input_subsystem)


def test_action_values_and_phases() -> None:
    """키 바인딩의 값과 시작·수행·취소 알림 순서를 검증합니다."""
    action: InputAction = InputAction("move")
    action.add_vector_2d_binding(KeyCode.W, KeyCode.S, KeyCode.A, KeyCode.D)
    action.add_axis_1d_binding(KeyCode.LEFT, KeyCode.RIGHT)
    received: list[InputActionContext] = []
    for signal in (action.started, action.performed, action.canceled):
        signal.connect(received.append)

    held: InputValue = InputValue(frozenset({KeyCode.W, KeyCode.D, KeyCode.RIGHT}))
    action._evaluate(held, InputValue())
    assert action.value == (1.0, 1.0)
    assert (action.is_active, action.was_pressed, action.was_released) == (True, True, False)

    action._evaluate(held, held)
    assert (action.is_active, action.was_pressed, action.was_released) == (True, False, False)

    opposed: InputValue = InputValue(held.pressed | {KeyCode.A, KeyCode.LEFT, KeyCode.S})
    action._evaluate(opposed, held)
    assert (action.is_active, action.was_pressed, action.was_released) == (False, False, True)
    assert received == [
        InputActionContext(InputPhase.STARTED, (1.0, 1.0)),
        InputActionContext(InputPhase.PERFORMED, (1.0, 1.0)),
        InputActionContext(InputPhase.PERFORMED, (1.0, 1.0)),
        InputActionContext(InputPhase.CANCELED, (0.0, 0.0)),
    ]

    action._evaluate(opposed, opposed)
    assert not action.was_released
    assert len(received) == 4


def test_subsystem_evaluates_keyboard_and_mouse_actions(fixture: _InputFixture) -> None:
    """활성 창의 키, 버튼, 커서, 휠 값이 프레임마다 액션에 반영되는지 검증합니다."""
    display, handle, state = fixture.open_window()
    shift: InputAction = fixture.input.add_action("shift")
    shift.add_button_binding(KeyCode.SHIFT)
    left_shift: InputAction = fixture.input.add_action("left_shift")
    left_shift.add_button_binding(KeyCode.LEFT_SHIFT)
    fire: InputAction = fixture.input.add_action("fire")
    fire.add_button_binding(ButtonCode.X2)
    position: InputAction = fixture.input.add_action("position")
    position.add_mouse_binding(MouseValue.POSITION)
    look: InputAction = fixture.input.add_action("look")
    look.add_mouse_binding(MouseValue.DELTA)
    zoom: InputAction = fixture.input.add_action("zoom")
    zoom.add_mouse_binding(MouseValue.WHEEL)
    fixture.tick()
    assert fixture.input.active_display is display

    fixture.tick()
    state.pressed_keys = {glfw.KEY_RIGHT_SHIFT}
    state.pressed_buttons = {glfw.MOUSE_BUTTON_5}
    state.cursor_position = (12.0, -3.0)
    fixture.glfw.emit(handle, "scroll", 0.0, 1.0)
    fixture.glfw.emit(handle, "scroll", 0.5, 1.0)
    fixture.tick()
    assert shift.was_pressed and fire.was_pressed
    assert not left_shift.is_active
    assert position.value == (12.0, -3.0)
    assert look.value == (12.0, -3.0)
    assert zoom.value == (0.5, 2.0)

    state.pressed_buttons = set()
    fixture.tick()
    assert shift.is_active and not shift.was_pressed
    assert fire.was_released
    assert position.value == (12.0, -3.0)
    assert look.value == zoom.value == (0.0, 0.0)


def test_focus_change_cancels_and_resynchronizes(fixture: _InputFixture) -> None:
    """포커스를 잃으면 액션이 취소되고, 되찾은 첫 프레임의 입력은 새 누름으로 보지 않는지 검증합니다."""
    first, first_handle, first_state = fixture.open_window()
    second, second_handle, second_state = fixture.open_window(focused=False)
    action: InputAction = fixture.input.add_action("jump")
    assert fixture.input.add_action("jump") is action
    action.add_button_binding(KeyCode.SPACE)
    phases: list[InputPhase] = []
    for signal in (action.started, action.canceled):
        signal.connect(lambda context: phases.append(context.phase))

    fixture.tick()
    first_state.pressed_keys = second_state.pressed_keys = {glfw.KEY_SPACE}
    fixture.tick()
    assert fixture.input.active_display is first
    assert phases == [InputPhase.STARTED]

    fixture.focus(first_handle, False)
    fixture.tick()
    assert fixture.input.active_display is None
    assert not action.was_released
    assert phases == [InputPhase.STARTED, InputPhase.CANCELED]

    fixture.focus(second_handle, True)
    fixture.tick()
    assert fixture.input.active_display is second
    assert action.is_active and not action.was_pressed
    assert phases == [InputPhase.STARTED, InputPhase.CANCELED]

    fixture.input.remove_action("jump")
    assert fixture.input.find_action_by_name("jump") is None
    assert phases[-1] is InputPhase.CANCELED


def test_disabled_input_is_not_collected(fixture: _InputFixture) -> None:
    """입력을 끄면 상태를 비우고 다시 켤 때까지 수집하지 않는지 검증합니다."""
    _, _, state = fixture.open_window()
    action: InputAction = fixture.input.add_action("attack")
    action.add_button_binding(KeyCode.A)
    fixture.tick()
    state.pressed_keys = {glfw.KEY_A}
    fixture.tick()
    assert action.was_pressed

    fixture.input.is_input_enabled = False
    fixture.tick()
    assert not action.is_active and not action.was_released

    fixture.input.is_input_enabled = True
    fixture.tick()
    assert action.is_active and not action.was_pressed


def test_focus_switch_in_one_frame_cancels_held_action(fixture: _InputFixture) -> None:
    """한 프레임 안에 다른 창으로 포커스가 옮겨가도 이전 입력을 취소하는지 검증합니다."""
    _, first_handle, first_state = fixture.open_window()
    _, second_handle, second_state = fixture.open_window(focused=False)
    action: InputAction = fixture.input.add_action("attack")
    action.add_button_binding(KeyCode.A)
    phases: list[InputPhase] = []
    for signal in (action.started, action.canceled):
        signal.connect(lambda context: phases.append(context.phase))

    fixture.tick()
    first_state.pressed_keys = second_state.pressed_keys = {glfw.KEY_A}
    fixture.tick()
    fixture.focus(first_handle, False)
    fixture.focus(second_handle, True)
    fixture.tick()
    assert phases == [InputPhase.STARTED, InputPhase.CANCELED]
    assert action.is_active


def test_binding_added_while_held_is_not_a_new_press(fixture: _InputFixture) -> None:
    """누르고 있던 키를 연결하면 새 누름으로 보지 않고, 같은 프레임에 새로 누른 키는 인식하는지 검증합니다."""
    _, _, state = fixture.open_window()
    state.pressed_keys = {glfw.KEY_SPACE}
    fixture.tick()
    pause: InputAction = fixture.input.add_action("pause")
    pause.add_button_binding(KeyCode.SPACE)
    minimap: InputAction = fixture.input.add_action("minimap")
    minimap.add_button_binding(KeyCode.M)
    started: list[str] = []
    pause.started.connect(lambda _: started.append("pause"))
    minimap.started.connect(lambda _: started.append("minimap"))

    state.pressed_keys = {glfw.KEY_SPACE, glfw.KEY_M}
    fixture.tick()
    assert pause.is_active and not pause.was_pressed
    assert minimap.was_pressed
    assert started == ["minimap"]

    state.pressed_keys = set()
    fixture.tick()
    assert pause.was_released
    state.pressed_keys = {glfw.KEY_SPACE}
    fixture.tick()
    assert started == ["minimap", "pause"]


def test_clear_bindings_cancels_active_action(fixture: _InputFixture) -> None:
    """활성 액션의 바인딩을 지우면 뗀 것이 아니라 취소로 알리는지 검증합니다."""
    _, _, state = fixture.open_window()
    action: InputAction = fixture.input.add_action("charge")
    action.add_button_binding(KeyCode.Q)
    canceled: list[InputActionContext] = []
    action.canceled.connect(canceled.append)
    fixture.tick()
    state.pressed_keys = {glfw.KEY_Q}
    fixture.tick()
    action.clear_bindings()
    fixture.tick()
    assert not action.is_active and not action.was_released
    assert canceled == [InputActionContext(InputPhase.CANCELED, (0.0, 0.0))]


def test_cursor_lock_follows_active_display(fixture: _InputFixture) -> None:
    """커서 고정이 활성 창을 따라가고 종료할 때 풀리는지 검증합니다."""
    _, first_handle, first_state = fixture.open_window()
    _, second_handle, second_state = fixture.open_window(focused=False)
    fixture.input.is_cursor_locked = True
    fixture.tick()
    assert first_state.cursor_mode == glfw.CURSOR_DISABLED

    fixture.focus(first_handle, False)
    fixture.focus(second_handle, True)
    fixture.tick()
    assert first_state.cursor_mode == glfw.CURSOR_NORMAL
    assert second_state.cursor_mode == glfw.CURSOR_DISABLED

    fixture.context.app.shutdown(fixture.context)
    assert second_state.cursor_mode == glfw.CURSOR_NORMAL


def test_active_display_is_released_on_close_and_destroy(fixture: _InputFixture) -> None:
    """활성 창이 닫히거나 직접 파괴된 뒤에도 입력 조회가 안전한지 검증합니다."""
    first, _, _ = fixture.open_window()
    _, second_handle, _ = fixture.open_window(focused=False)
    fixture.tick()
    assert fixture.input.active_display is first
    fixture.displays.destroy_display(first)
    assert fixture.input.active_display is None
    fixture.tick()

    fixture.focus(second_handle, True)
    fixture.tick()
    assert fixture.input.active_display is not None
    fixture.glfw.emit(second_handle, "close")
    assert fixture.context.engine.routine(fixture.context) is SystemStatus.SUCCESS
    assert fixture.input.active_display is None


def test_subsystem_requires_display_and_event_subsystems(mock_glfw: MockGLFW) -> None:
    """창이나 이벤트 서브시스템이 없으면 시작을 거부하는지 검증합니다."""
    context: SystemContext = SystemContext(Engine(), App())
    context.engine.add_subsystem(DisplaySubsystem)
    with pytest.raises(RuntimeError, match="EventSubsystem"):
        InputSubsystem().on_startup(context)


def test_shutdown_disconnects_events(fixture: _InputFixture) -> None:
    """앱을 종료하면 이벤트 구독이 모두 해제되는지 검증합니다."""
    fixture.context.app.shutdown(fixture.context)
    fixture.open_window()
    events: EventSubsystem | None = fixture.context.engine.get_subsystem(EventSubsystem)
    assert events is not None
    events.on_tick(fixture.context)
    assert fixture.input._active_display_id is None
    assert fixture.input._connections == []
