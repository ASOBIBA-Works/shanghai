"""입력 액션과 키·마우스 바인딩, 실행 단계 및 콜백 컨텍스트를 정의합니다."""

from dataclasses import dataclass
from enum import Enum, auto

from ..core import Signal
from .input_provider import InputProvider
from .input_states import ButtonCode, KeyCode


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
class _KeyBinding:
    """키보드 키를 버튼으로 사용하는 바인딩을 정의합니다."""

    key: KeyCode
    """버튼으로 사용할 키."""


@dataclass(frozen=True, slots=True)
class _MouseButtonBinding:
    """마우스 버튼을 사용하는 바인딩을 정의합니다."""

    button: ButtonCode
    """연결된 마우스 버튼."""


@dataclass(frozen=True, slots=True)
class _Axis1DBinding:
    """하나의 축 값을 만드는 바인딩을 정의합니다."""

    negative: KeyCode
    """음의 방향 키."""

    positive: KeyCode
    """양의 방향 키."""


@dataclass(frozen=True, slots=True)
class _Vector2DBinding:
    """두 축으로 이루어진 벡터 값을 만드는 바인딩을 정의합니다."""

    up: KeyCode
    """위쪽 방향 키."""

    down: KeyCode
    """아래쪽 방향 키."""

    left: KeyCode
    """왼쪽 방향 키."""

    right: KeyCode
    """오른쪽 방향 키."""


class _MouseSource(Enum):
    """마우스 바인딩이 읽을 값의 종류를 정의합니다."""

    POSITION = auto()
    """커서 좌표를 의미합니다."""

    DELTA = auto()
    """커서 이동량을 의미합니다."""

    WHEEL = auto()
    """휠 변화량을 의미합니다."""


@dataclass(frozen=True, slots=True)
class _MouseValueBinding:
    """마우스의 좌표나 변화량을 사용하는 바인딩을 정의합니다."""

    source: _MouseSource
    """읽을 값의 종류."""


type _Binding = _KeyBinding | _MouseButtonBinding | _Axis1DBinding | _Vector2DBinding | _MouseValueBinding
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
        """이번 프레임에 입력이 비활성에서 활성으로 바뀌었는지 반환합니다."""
        return self._was_pressed

    @property
    def was_released(self) -> bool:
        """이번 프레임에 입력이 활성에서 비활성으로 바뀌었는지 반환합니다."""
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
        """입력이 활성에서 비활성으로 바뀔 때 발송하는 시그널을 반환합니다."""
        return self._canceled

    def add_button_binding(self, key: KeyCode) -> None:
        """지정한 키를 해당 입력 액션의 버튼으로 연결합니다.

        Args:
            key: 버튼으로 사용할 키
        """
        self._bindings.append(_KeyBinding(key))

    def add_mouse_button_binding(self, button: ButtonCode) -> None:
        """지정한 마우스 버튼을 해당 입력 액션에 연결합니다.

        Args:
            button: 연결할 마우스 버튼
        """
        self._bindings.append(_MouseButtonBinding(button))

    def add_axis_1d_binding(self, negative: KeyCode, positive: KeyCode) -> None:
        """지정한 두 키를 입력 축의 음의 방향과 양의 방향에 연결합니다.

        Args:
            negative: 음의 방향 키
            positive: 양의 방향 키
        """
        self._bindings.append(_Axis1DBinding(negative, positive))

    def add_vector_2d_binding(self, up: KeyCode, down: KeyCode, left: KeyCode, right: KeyCode) -> None:
        """지정한 네 키를 입력 벡터의 상하좌우 방향에 연결합니다.

        Args:
            up: 위쪽 방향 키
            down: 아래쪽 방향 키
            left: 왼쪽 방향 키
            right: 오른쪽 방향 키
        """
        self._bindings.append(_Vector2DBinding(up, down, left, right))

    def add_mouse_position_binding(self) -> None:
        """클라이언트 영역 기준 커서 좌표를 해당 입력 액션에 연결합니다."""
        self._bindings.append(_MouseValueBinding(_MouseSource.POSITION))

    def add_mouse_delta_binding(self) -> None:
        """프레임마다의 커서 이동량을 해당 입력 액션에 연결합니다."""
        self._bindings.append(_MouseValueBinding(_MouseSource.DELTA))

    def add_mouse_wheel_binding(self) -> None:
        """프레임마다의 가로와 세로 휠 변화량을 해당 입력 액션에 연결합니다."""
        self._bindings.append(_MouseValueBinding(_MouseSource.WHEEL))

    def clear_bindings(self) -> None:
        """해당 입력 액션에 등록된 키와 버튼 연결을 모두 지웁니다."""
        self._bindings.clear()

    def _evaluate(self, provider: InputProvider) -> None:
        was_active: bool = self._is_active
        self._value = self._compute_value(provider)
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

    def _synchronize(self, provider: InputProvider) -> None:
        self._value = self._compute_value(provider)
        self._is_active = self._value != (0.0, 0.0)

    def _compute_value(self, provider: InputProvider) -> tuple[float, float]:
        x: float = 0.0
        y: float = 0.0
        mouse_x: float = 0.0
        mouse_y: float = 0.0
        for binding in self._bindings:
            match binding:
                case _KeyBinding(key):
                    if key in provider.keys:
                        x = 1.0
                case _MouseButtonBinding(button):
                    if provider.buttons & button:
                        x = 1.0
                case _Axis1DBinding(negative, positive):
                    x += _get_axis(provider, negative, positive)
                case _Vector2DBinding(up, down, left, right):
                    x += _get_axis(provider, left, right)
                    y += _get_axis(provider, down, up)
                case _MouseValueBinding(source):
                    source_x, source_y = _get_mouse_value(provider, source)
                    mouse_x += source_x
                    mouse_y += source_y

        return max(-1.0, min(1.0, x)) + mouse_x, max(-1.0, min(1.0, y)) + mouse_y


def _get_axis(provider: InputProvider, negative: KeyCode, positive: KeyCode) -> float:
    return float(positive in provider.keys) - float(negative in provider.keys)


def _get_mouse_value(provider: InputProvider, source: _MouseSource) -> tuple[float, float]:
    match source:
        case _MouseSource.POSITION:
            return provider.mouse_position
        case _MouseSource.DELTA:
            return provider.mouse_delta
        case _MouseSource.WHEEL:
            return provider.wheel_delta
