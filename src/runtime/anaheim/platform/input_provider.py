"""입력 액션 평가에 쓰는 한 프레임의 키와 마우스 상태를 정의합니다."""

from dataclasses import dataclass, field

from .input_states import ButtonCode, KeyCode


@dataclass(slots=True)
class InputProvider:
    """한 프레임 동안 수집한 키와 마우스 상태를 정의합니다."""

    keys: set[KeyCode] = field(default_factory=set)
    """눌려 있는 키 목록."""

    buttons: ButtonCode = ButtonCode.NONE
    """눌려 있는 마우스 버튼."""

    mouse_position: tuple[float, float] = (0.0, 0.0)
    """클라이언트 영역 기준 커서 좌표."""

    mouse_delta: tuple[float, float] = (0.0, 0.0)
    """직전 프레임 이후의 커서 이동량."""

    wheel_delta: tuple[float, float] = (0.0, 0.0)
    """직전 프레임 이후의 가로와 세로 휠 변화량."""
