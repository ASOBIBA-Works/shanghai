"""창 생성 옵션과 디스플레이 이벤트 데이터 형식을 검증합니다."""

from dataclasses import FrozenInstanceError
from typing import Any, cast

import pytest

from shanghai.platform import (
    DisplayCloseEvent,
    DisplayCreateEvent,
    DisplayDestroyEvent,
    DisplayFocusEvent,
    DisplayMoveEvent,
    DisplayOptions,
    DisplayResizeEvent,
    DisplayShowMode,
)


def test_display_show_mode_members() -> None:
    """DisplayShowMode 열거형 멤버가 모두 정의되어 있는지 검증합니다."""
    assert set(DisplayShowMode.__members__) == {"NORMAL", "HIDDEN", "MINIMIZED", "MAXIMIZED", "FULLSCREEN"}


def test_display_options_defaults_and_immutability() -> None:
    """DisplayOptions 기본값과 불변성을 검증합니다."""
    options: DisplayOptions = DisplayOptions()
    assert options.caption == "shanghai"
    assert options.width == 1280
    assert options.height == 720
    assert options.resizable is True
    assert options.position is None
    assert options.bordered is True
    assert options.always_on_top is False
    assert options.show_mode is DisplayShowMode.NORMAL

    with pytest.raises(FrozenInstanceError):
        cast(Any, options).width = 800


@pytest.mark.parametrize(
    ("event", "field_name", "new_value"),
    [
        (DisplayCreateEvent(display_id=1), "display_id", 2),
        (DisplayCloseEvent(display_id=1), "display_id", 2),
        (DisplayDestroyEvent(display_id=1), "display_id", 2),
        (DisplayFocusEvent(display_id=1, is_focused=True), "is_focused", False),
        (DisplayMoveEvent(display_id=1, position=(10, 20)), "position", (30, 40)),
        (DisplayResizeEvent(display_id=1, client_size=(800, 600)), "client_size", (1024, 768)),
    ],
)
def test_display_events_are_frozen(event: object, field_name: str, new_value: object) -> None:
    """모든 디스플레이 이벤트 데이터클래스가 불변 객체인지 검증합니다."""
    with pytest.raises(FrozenInstanceError):
        setattr(event, field_name, new_value)
