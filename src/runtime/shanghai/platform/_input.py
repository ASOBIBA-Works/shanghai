"""키보드·마우스 상태 수집과 입력 액션 평가 기능을 제공합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, override

import glfw

from ..core import AppSubsystem, Signal, SystemStatus
from ._display import Display, DisplaySubsystem
from ._events import DisplayCloseEvent, DisplayCreateEvent, DisplayFocusEvent, InputScrollEvent
from ._glfw import _glfw_operation

if TYPE_CHECKING:
    from ..core import SystemContext
    from ._glfw import GLFWWindow


class KeyCode(Enum):
    """키보드 입력을 식별하는 코드를 정의합니다.

    Note:
        각 값은 해당 입력으로 인정할 GLFW 키 목록이며, 그중 하나라도 눌려 있으면 눌린 것으로 봅니다.
    """

    BACKSPACE = (glfw.KEY_BACKSPACE,)
    """백스페이스 키를 의미합니다."""

    TAB = (glfw.KEY_TAB,)
    """탭 키를 의미합니다."""

    ENTER = (glfw.KEY_ENTER, glfw.KEY_KP_ENTER)
    """엔터 키를 의미합니다."""

    SHIFT = (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
    """좌우를 구분하지 않는 시프트 키를 의미합니다."""

    CONTROL = (glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL)
    """좌우를 구분하지 않는 컨트롤 키를 의미합니다."""

    ALT = (glfw.KEY_LEFT_ALT, glfw.KEY_RIGHT_ALT)
    """좌우를 구분하지 않는 알트 키를 의미합니다."""

    PAUSE = (glfw.KEY_PAUSE,)
    """일시 정지 키를 의미합니다."""

    CAPS_LOCK = (glfw.KEY_CAPS_LOCK,)
    """대문자 잠금 키를 의미합니다."""

    ESCAPE = (glfw.KEY_ESCAPE,)
    """이스케이프 키를 의미합니다."""

    SPACE = (glfw.KEY_SPACE,)
    """스페이스바 키를 의미합니다."""

    PAGE_UP = (glfw.KEY_PAGE_UP,)
    """이전 페이지 이동 키를 의미합니다."""

    PAGE_DOWN = (glfw.KEY_PAGE_DOWN,)
    """다음 페이지 이동 키를 의미합니다."""

    END = (glfw.KEY_END,)
    """엔드 키를 의미합니다."""

    HOME = (glfw.KEY_HOME,)
    """홈 키를 의미합니다."""

    LEFT = (glfw.KEY_LEFT,)
    """왼쪽 방향 키를 의미합니다."""

    UP = (glfw.KEY_UP,)
    """위쪽 방향 키를 의미합니다."""

    RIGHT = (glfw.KEY_RIGHT,)
    """오른쪽 방향 키를 의미합니다."""

    DOWN = (glfw.KEY_DOWN,)
    """아래쪽 방향 키를 의미합니다."""

    PRINT_SCREEN = (glfw.KEY_PRINT_SCREEN,)
    """화면 캡처 키를 의미합니다."""

    INSERT = (glfw.KEY_INSERT,)
    """삽입 키를 의미합니다."""

    DELETE = (glfw.KEY_DELETE,)
    """삭제 키를 의미합니다."""

    D0 = (glfw.KEY_0,)
    """키보드 상단의 숫자 0 키를 의미합니다."""

    D1 = (glfw.KEY_1,)
    """키보드 상단의 숫자 1 키를 의미합니다."""

    D2 = (glfw.KEY_2,)
    """키보드 상단의 숫자 2 키를 의미합니다."""

    D3 = (glfw.KEY_3,)
    """키보드 상단의 숫자 3 키를 의미합니다."""

    D4 = (glfw.KEY_4,)
    """키보드 상단의 숫자 4 키를 의미합니다."""

    D5 = (glfw.KEY_5,)
    """키보드 상단의 숫자 5 키를 의미합니다."""

    D6 = (glfw.KEY_6,)
    """키보드 상단의 숫자 6 키를 의미합니다."""

    D7 = (glfw.KEY_7,)
    """키보드 상단의 숫자 7 키를 의미합니다."""

    D8 = (glfw.KEY_8,)
    """키보드 상단의 숫자 8 키를 의미합니다."""

    D9 = (glfw.KEY_9,)
    """키보드 상단의 숫자 9 키를 의미합니다."""

    A = (glfw.KEY_A,)
    """알파벳 에이 키를 의미합니다."""

    B = (glfw.KEY_B,)
    """알파벳 비 키를 의미합니다."""

    C = (glfw.KEY_C,)
    """알파벳 씨 키를 의미합니다."""

    D = (glfw.KEY_D,)
    """알파벳 디 키를 의미합니다."""

    E = (glfw.KEY_E,)
    """알파벳 이 키를 의미합니다."""

    F = (glfw.KEY_F,)
    """알파벳 에프 키를 의미합니다."""

    G = (glfw.KEY_G,)
    """알파벳 지 키를 의미합니다."""

    H = (glfw.KEY_H,)
    """알파벳 에이치 키를 의미합니다."""

    I = (glfw.KEY_I,)
    """알파벳 아이 키를 의미합니다."""

    J = (glfw.KEY_J,)
    """알파벳 제이 키를 의미합니다."""

    K = (glfw.KEY_K,)
    """알파벳 케이 키를 의미합니다."""

    L = (glfw.KEY_L,)
    """알파벳 엘 키를 의미합니다."""

    M = (glfw.KEY_M,)
    """알파벳 엠 키를 의미합니다."""

    N = (glfw.KEY_N,)
    """알파벳 엔 키를 의미합니다."""

    O = (glfw.KEY_O,)
    """알파벳 오 키를 의미합니다."""

    P = (glfw.KEY_P,)
    """알파벳 피 키를 의미합니다."""

    Q = (glfw.KEY_Q,)
    """알파벳 큐 키를 의미합니다."""

    R = (glfw.KEY_R,)
    """알파벳 알 키를 의미합니다."""

    S = (glfw.KEY_S,)
    """알파벳 에스 키를 의미합니다."""

    T = (glfw.KEY_T,)
    """알파벳 티 키를 의미합니다."""

    U = (glfw.KEY_U,)
    """알파벳 유 키를 의미합니다."""

    V = (glfw.KEY_V,)
    """알파벳 브이 키를 의미합니다."""

    W = (glfw.KEY_W,)
    """알파벳 더블유 키를 의미합니다."""

    X = (glfw.KEY_X,)
    """알파벳 엑스 키를 의미합니다."""

    Y = (glfw.KEY_Y,)
    """알파벳 와이 키를 의미합니다."""

    Z = (glfw.KEY_Z,)
    """알파벳 제트 키를 의미합니다."""

    LEFT_SUPER = (glfw.KEY_LEFT_SUPER,)
    """왼쪽 운영체제 로고 키를 의미합니다."""

    RIGHT_SUPER = (glfw.KEY_RIGHT_SUPER,)
    """오른쪽 운영체제 로고 키를 의미합니다."""

    NUMPAD0 = (glfw.KEY_KP_0,)
    """숫자 키패드의 0 키를 의미합니다."""

    NUMPAD1 = (glfw.KEY_KP_1,)
    """숫자 키패드의 1 키를 의미합니다."""

    NUMPAD2 = (glfw.KEY_KP_2,)
    """숫자 키패드의 2 키를 의미합니다."""

    NUMPAD3 = (glfw.KEY_KP_3,)
    """숫자 키패드의 3 키를 의미합니다."""

    NUMPAD4 = (glfw.KEY_KP_4,)
    """숫자 키패드의 4 키를 의미합니다."""

    NUMPAD5 = (glfw.KEY_KP_5,)
    """숫자 키패드의 5 키를 의미합니다."""

    NUMPAD6 = (glfw.KEY_KP_6,)
    """숫자 키패드의 6 키를 의미합니다."""

    NUMPAD7 = (glfw.KEY_KP_7,)
    """숫자 키패드의 7 키를 의미합니다."""

    NUMPAD8 = (glfw.KEY_KP_8,)
    """숫자 키패드의 8 키를 의미합니다."""

    NUMPAD9 = (glfw.KEY_KP_9,)
    """숫자 키패드의 9 키를 의미합니다."""

    MULTIPLY = (glfw.KEY_KP_MULTIPLY,)
    """숫자 키패드의 곱하기 키를 의미합니다."""

    ADD = (glfw.KEY_KP_ADD,)
    """숫자 키패드의 더하기 키를 의미합니다."""

    SUBTRACT = (glfw.KEY_KP_SUBTRACT,)
    """숫자 키패드의 빼기 키를 의미합니다."""

    DECIMAL = (glfw.KEY_KP_DECIMAL,)
    """숫자 키패드의 소수점 키를 의미합니다."""

    DIVIDE = (glfw.KEY_KP_DIVIDE,)
    """숫자 키패드의 나누기 키를 의미합니다."""

    F1 = (glfw.KEY_F1,)
    """1번 기능 키를 의미합니다."""

    F2 = (glfw.KEY_F2,)
    """2번 기능 키를 의미합니다."""

    F3 = (glfw.KEY_F3,)
    """3번 기능 키를 의미합니다."""

    F4 = (glfw.KEY_F4,)
    """4번 기능 키를 의미합니다."""

    F5 = (glfw.KEY_F5,)
    """5번 기능 키를 의미합니다."""

    F6 = (glfw.KEY_F6,)
    """6번 기능 키를 의미합니다."""

    F7 = (glfw.KEY_F7,)
    """7번 기능 키를 의미합니다."""

    F8 = (glfw.KEY_F8,)
    """8번 기능 키를 의미합니다."""

    F9 = (glfw.KEY_F9,)
    """9번 기능 키를 의미합니다."""

    F10 = (glfw.KEY_F10,)
    """10번 기능 키를 의미합니다."""

    F11 = (glfw.KEY_F11,)
    """11번 기능 키를 의미합니다."""

    F12 = (glfw.KEY_F12,)
    """12번 기능 키를 의미합니다."""

    NUM_LOCK = (glfw.KEY_NUM_LOCK,)
    """숫자 키패드 잠금 키를 의미합니다."""

    SCROLL_LOCK = (glfw.KEY_SCROLL_LOCK,)
    """스크롤 잠금 키를 의미합니다."""

    LEFT_SHIFT = (glfw.KEY_LEFT_SHIFT,)
    """왼쪽 시프트 키를 의미합니다."""

    RIGHT_SHIFT = (glfw.KEY_RIGHT_SHIFT,)
    """오른쪽 시프트 키를 의미합니다."""

    LEFT_CONTROL = (glfw.KEY_LEFT_CONTROL,)
    """왼쪽 컨트롤 키를 의미합니다."""

    RIGHT_CONTROL = (glfw.KEY_RIGHT_CONTROL,)
    """오른쪽 컨트롤 키를 의미합니다."""

    LEFT_ALT = (glfw.KEY_LEFT_ALT,)
    """왼쪽 알트 키를 의미합니다."""

    RIGHT_ALT = (glfw.KEY_RIGHT_ALT,)
    """오른쪽 알트 키를 의미합니다."""


class ButtonCode(Enum):
    """마우스 버튼 입력을 식별하는 코드를 정의합니다."""

    LEFT = glfw.MOUSE_BUTTON_LEFT
    """마우스 왼쪽 버튼을 의미합니다."""

    RIGHT = glfw.MOUSE_BUTTON_RIGHT
    """마우스 오른쪽 버튼을 의미합니다."""

    MIDDLE = glfw.MOUSE_BUTTON_MIDDLE
    """마우스 가운데 버튼을 의미합니다."""

    X1 = glfw.MOUSE_BUTTON_4
    """마우스의 첫 번째 보조 버튼을 의미합니다."""

    X2 = glfw.MOUSE_BUTTON_5
    """마우스의 두 번째 보조 버튼을 의미합니다."""


type InputControl = KeyCode | ButtonCode
"""눌림 여부를 갖는 키와 마우스 버튼 타입."""


class MouseValue(Enum):
    """입력 액션에 연결할 마우스 값의 종류를 정의합니다."""

    POSITION = auto()
    """클라이언트 영역 기준 커서 좌표를 의미합니다."""

    DELTA = auto()
    """프레임마다의 커서 이동량을 의미합니다."""

    WHEEL = auto()
    """프레임마다의 가로와 세로 휠 변화량을 의미합니다."""


@dataclass(frozen=True, slots=True)
class _InputValue:
    """한 프레임 동안 수집한 키, 마우스 버튼, 마우스 값을 정의합니다."""

    pressed: frozenset[InputControl] = frozenset()
    """눌려 있는 키와 마우스 버튼."""

    mouse_position: tuple[float, float] = (0.0, 0.0)
    """클라이언트 영역 기준 커서 좌표."""

    mouse_delta: tuple[float, float] = (0.0, 0.0)
    """직전 프레임 이후의 커서 이동량."""

    wheel_delta: tuple[float, float] = (0.0, 0.0)
    """직전 프레임 이후의 가로와 세로 휠 변화량."""


class InputPhase(Enum):
    """입력 액션의 시작, 수행 및 해제 단계를 정의합니다."""

    STARTED = auto()
    """입력 동작이 시작된 단계를 의미합니다."""

    PERFORMED = auto()
    """입력 동작이 수행된 단계를 의미합니다."""

    CANCELED = auto()
    """입력 동작이 해제되거나 취소된 단계를 의미합니다."""


@dataclass(frozen=True, slots=True)
class InputActionContext:
    """입력 액션 평가 결과를 리스너에 전달하는 데이터를 정의합니다."""

    phase: InputPhase
    """현재 입력 동작의 진행 단계."""

    value: tuple[float, float]
    """버튼 또는 방향 입력에서 계산된 2차원 입력 값."""


@dataclass(frozen=True, slots=True)
class _ButtonBinding:
    """키나 마우스 버튼 하나를 사용하는 바인딩을 정의합니다."""

    control: InputControl
    """버튼으로 사용할 키 또는 마우스 버튼."""


@dataclass(frozen=True, slots=True)
class _AxisBinding:
    """서로 반대 방향인 두 입력으로 축 하나의 값을 만드는 바인딩을 정의합니다."""

    negative: InputControl
    """음의 방향 키 또는 마우스 버튼."""

    positive: InputControl
    """양의 방향 키 또는 마우스 버튼."""

    is_vertical: bool = False
    """입력 값의 세로 성분에 반영할지 여부."""


@dataclass(frozen=True, slots=True)
class _MouseBinding:
    """마우스의 좌표나 변화량을 사용하는 바인딩을 정의합니다."""

    value: MouseValue
    """읽을 마우스 값의 종류."""


type _Binding = _ButtonBinding | _AxisBinding | _MouseBinding
"""입력 액션에 등록할 수 있는 바인딩 타입."""


class InputAction:
    """키와 버튼 바인딩을 평가해 게임이 소비하는 입력 상태와 콜백을 제공합니다."""

    def __init__(self, name: str) -> None:
        """바인딩이 없는 입력 액션을 초기화합니다.

        Args:
            name: 입력 액션을 등록하고 조회할 때 사용할 이름
        """
        self._name: str = name
        self._bindings: list[_Binding] = []
        self._value: tuple[float, float] = (0.0, 0.0)
        self._is_active: bool = False
        self._was_pressed: bool = False
        self._was_released: bool = False
        self._needs_sync: bool = False

        self._started: Signal[InputActionContext] = Signal()
        self._performed: Signal[InputActionContext] = Signal()
        self._canceled: Signal[InputActionContext] = Signal()

    @property
    def name(self) -> str:
        """해당 입력 액션의 이름을 반환합니다."""
        return self._name

    @property
    def is_active(self) -> bool:
        """유효한 방향 또는 버튼 입력이 있는지 반환합니다."""
        return self._is_active

    @property
    def was_pressed(self) -> bool:
        """이번 프레임에 새로 입력해 활성으로 바뀌었는지 반환합니다."""
        return self._was_pressed

    @property
    def was_released(self) -> bool:
        """이번 프레임에 입력을 떼어 비활성으로 바뀌었는지 반환하며, 취소된 경우는 제외합니다."""
        return self._was_released

    @property
    def value(self) -> tuple[float, float]:
        """현재 키와 마우스 상태에서 계산한 입력값을 반환합니다."""
        return self._value

    @property
    def started(self) -> Signal[InputActionContext]:
        """입력이 비활성에서 활성으로 바뀔 때 발송하는 시그널을 반환합니다."""
        return self._started

    @property
    def performed(self) -> Signal[InputActionContext]:
        """입력이 활성인 동안 갱신마다 발송하는 시그널을 반환합니다."""
        return self._performed

    @property
    def canceled(self) -> Signal[InputActionContext]:
        """입력을 떼거나 입력이 취소되어 비활성으로 바뀔 때 발송하는 시그널을 반환합니다."""
        return self._canceled

    def add_button_binding(self, control: InputControl) -> None:
        """지정한 키나 마우스 버튼을 해당 입력 액션의 버튼으로 연결합니다.

        Args:
            control: 버튼으로 사용할 키 또는 마우스 버튼
        """
        self._add_binding(_ButtonBinding(control))

    def add_axis_1d_binding(self, negative: InputControl, positive: InputControl) -> None:
        """지정한 두 키를 입력 축의 음의 방향과 양의 방향에 연결합니다.

        Args:
            negative: 음의 방향 키
            positive: 양의 방향 키
        """
        self._add_binding(_AxisBinding(negative, positive))

    def add_vector_2d_binding(
        self, up: InputControl, down: InputControl, left: InputControl, right: InputControl
    ) -> None:
        """지정한 네 키를 입력 벡터의 상하좌우 방향에 연결합니다.

        Args:
            up: 위쪽 방향 키
            down: 아래쪽 방향 키
            left: 왼쪽 방향 키
            right: 오른쪽 방향 키
        """
        self._add_binding(_AxisBinding(left, right))
        self._add_binding(_AxisBinding(down, up, is_vertical=True))

    def add_mouse_binding(self, value: MouseValue) -> None:
        """지정한 마우스 값을 해당 입력 액션에 연결합니다.

        Args:
            value: 연결할 마우스 값의 종류
        """
        self._add_binding(_MouseBinding(value))

    def clear_bindings(self) -> None:
        """해당 입력 액션에 등록된 연결을 모두 지우고, 활성 상태였으면 취소합니다."""
        self._bindings.clear()
        self._cancel()

    def _add_binding(self, binding: _Binding) -> None:
        self._bindings.append(binding)
        self._needs_sync = True

    def _evaluate(self, current: _InputValue, previous: _InputValue) -> None:
        if self._needs_sync:
            self._synchronize(previous)

        was_active: bool = self._is_active
        self._value = self._compute_value(current)
        self._is_active = self._value != (0.0, 0.0)
        self._was_pressed = self._is_active and not was_active
        self._was_released = was_active and not self._is_active

        if self._was_released:
            self._canceled.emit(InputActionContext(InputPhase.CANCELED, self._value))
            return

        if self._was_pressed:
            self._started.emit(InputActionContext(InputPhase.STARTED, self._value))

        if self._is_active:
            self._performed.emit(InputActionContext(InputPhase.PERFORMED, self._value))

    def _synchronize(self, current: _InputValue) -> None:
        self._value = self._compute_value(current)
        self._is_active = self._value != (0.0, 0.0)
        self._was_pressed = False
        self._was_released = False
        self._needs_sync = False

    def _cancel(self) -> None:
        was_active: bool = self._is_active
        self._synchronize(_InputValue())
        if was_active:
            self._canceled.emit(InputActionContext(InputPhase.CANCELED, self._value))

    def _compute_value(self, current: _InputValue) -> tuple[float, float]:
        x: float = 0.0
        y: float = 0.0
        mouse_x: float = 0.0
        mouse_y: float = 0.0
        for binding in self._bindings:
            match binding:
                case _ButtonBinding(control):
                    if control in current.pressed:
                        x = 1.0
                case _AxisBinding(negative, positive, is_vertical):
                    axis: float = float(positive in current.pressed) - float(negative in current.pressed)
                    if is_vertical:
                        y += axis
                    else:
                        x += axis
                case _MouseBinding(value):
                    value_x, value_y = _get_mouse_value(current, value)
                    mouse_x += value_x
                    mouse_y += value_y

        return max(-1.0, min(1.0, x)) + mouse_x, max(-1.0, min(1.0, y)) + mouse_y


def _get_mouse_value(current: _InputValue, value: MouseValue) -> tuple[float, float]:
    match value:
        case MouseValue.POSITION:
            return current.mouse_position
        case MouseValue.DELTA:
            return current.mouse_delta
        case MouseValue.WHEEL:
            return current.wheel_delta


class InputSubsystem(AppSubsystem):
    """활성 창의 입력 상태를 수집하고 등록된 입력 액션을 평가하는 기능을 제공합니다."""

    def __init__(self) -> None:
        """입력을 받을 창과 액션이 없는 상태로 초기화합니다."""
        super().__init__(0)
        self._display_subsystem: DisplaySubsystem | None = None
        self._active_display_id: int | None = None

        self._actions: dict[str, InputAction] = {}
        self._is_input_enabled: bool = True
        self._needs_input_sync: bool = False
        self._last_value: _InputValue = _InputValue()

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
            RuntimeError: 엔진에 DisplaySubsystem이 없는 경우
        """
        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        if display_subsystem is None:
            raise RuntimeError("입력을 받으려면 엔진에 DisplaySubsystem을 추가해야 합니다.")

        self._display_subsystem = display_subsystem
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
        can_receive: bool = self._is_input_enabled and display is not None and display.focused
        is_synchronizing: bool = self._needs_input_sync
        self._needs_input_sync = not can_receive
        if is_synchronizing or not can_receive:
            self._reset_input()

        if display is None or not can_receive:
            return SystemStatus.CONTINUE

        previous: _InputValue = self._last_value
        current: _InputValue = self._poll_input(display._native_handle)
        self._last_value = current
        for action in tuple(self._actions.values()):
            if self._actions.get(action.name) is not action:
                continue

            if is_synchronizing:
                action._synchronize(current)
            else:
                action._evaluate(current, previous)

        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        """앱이 해당 서브시스템을 종료할 때 커서 및 입력 상태를 정리합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트
        """
        try:
            self.is_cursor_locked = False
            self._reset_input()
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
            action._cancel()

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

    def _poll_input(self, handle: GLFWWindow) -> _InputValue:
        with _glfw_operation("입력 상태 조회"):
            x, y = glfw.get_cursor_pos(handle)
            keys: set[InputControl] = {
                key for key in KeyCode if any(glfw.get_key(handle, code) == glfw.PRESS for code in key.value)
            }
            buttons: set[InputControl] = {
                button for button in ButtonCode if glfw.get_mouse_button(handle, button.value) == glfw.PRESS
            }

        last_x, last_y = self._last_mouse_position or (x, y)
        wheel_delta: tuple[float, float] = self._pending_wheel_delta
        self._last_mouse_position = (x, y)
        self._pending_wheel_delta = (0.0, 0.0)
        return _InputValue(frozenset(keys | buttons), (x, y), (x - last_x, y - last_y), wheel_delta)

    def _reset_input(self) -> None:
        self._last_value = _InputValue()
        self._last_mouse_position = None
        self._pending_wheel_delta = (0.0, 0.0)
        for action in tuple(self._actions.values()):
            action._cancel()
