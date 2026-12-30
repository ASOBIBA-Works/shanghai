"""키보드 키, 마우스 버튼 및 마우스 값의 식별자와 프레임별 입력 값을 정의합니다."""

from dataclasses import dataclass
from enum import Enum, auto

import glfw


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
class InputValue:
    """한 프레임 동안 수집한 키, 마우스 버튼, 마우스 값을 정의합니다."""

    pressed: frozenset[InputControl] = frozenset()
    """눌려 있는 키와 마우스 버튼."""

    mouse_position: tuple[float, float] = (0.0, 0.0)
    """클라이언트 영역 기준 커서 좌표."""

    mouse_delta: tuple[float, float] = (0.0, 0.0)
    """직전 프레임 이후의 커서 이동량."""

    wheel_delta: tuple[float, float] = (0.0, 0.0)
    """직전 프레임 이후의 가로와 세로 휠 변화량."""
