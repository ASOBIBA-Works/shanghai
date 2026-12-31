"""입력 액션과 키·마우스 바인딩, 실행 단계 및 콜백 컨텍스트를 정의합니다."""

from dataclasses import dataclass
from enum import Enum, auto

from ..core import Signal
from .input_states import InputControl, InputValue, MouseValue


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

    def _evaluate(self, current: InputValue, previous: InputValue) -> None:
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

    def _synchronize(self, current: InputValue) -> None:
        self._value = self._compute_value(current)
        self._is_active = self._value != (0.0, 0.0)
        self._was_pressed = False
        self._was_released = False
        self._needs_sync = False

    def _cancel(self) -> None:
        was_active: bool = self._is_active
        self._synchronize(InputValue())
        if was_active:
            self._canceled.emit(InputActionContext(InputPhase.CANCELED, self._value))

    def _compute_value(self, current: InputValue) -> tuple[float, float]:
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


def _get_mouse_value(current: InputValue, value: MouseValue) -> tuple[float, float]:
    match value:
        case MouseValue.POSITION:
            return current.mouse_position
        case MouseValue.DELTA:
            return current.mouse_delta
        case MouseValue.WHEEL:
            return current.wheel_delta
