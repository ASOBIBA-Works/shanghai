"""DisplaySubsystem의 창 생성·롤백·조회·파괴 및 생명주기를 검증합니다."""

from __future__ import annotations

from typing import Any, cast

import pytest

from anaheim.core import App, Engine, SystemContext, SystemStatus
from anaheim.platform import Display, DisplayOptions, DisplayShowMode, DisplaySubsystem

from .conftest import MockSDL


@pytest.fixture
def context() -> SystemContext:
    """테스트용 실행 컨텍스트를 생성합니다."""
    return SystemContext(Engine(), App())


def test_default_priority_and_startup(mock_sdl: MockSDL, context: SystemContext) -> None:
    """기본 우선순위(10)와 on_startup 성공·실패 처리를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    assert subsystem.priority == 10

    assert subsystem.on_startup(context) is SystemStatus.CONTINUE
    assert ("InitSubSystem", str(mock_sdl.INIT_VIDEO)) in mock_sdl.calls

    mock_sdl.results["InitSubSystem"] = False
    with pytest.raises(RuntimeError, match="SDL 비디오 초기화"):
        subsystem.on_startup(context)


@pytest.mark.parametrize(
    "options",
    [
        DisplayOptions(width=0),
        DisplayOptions(height=-5),
        DisplayOptions(width=Display.MAX_WINDOW_SIZE + 1),
        DisplayOptions(height=Display.MAX_WINDOW_SIZE + 1),
        DisplayOptions(caption="bad\0title"),
    ],
)
def test_create_display_validates_options_before_sdl_call(mock_sdl: MockSDL, options: DisplayOptions) -> None:
    """옵션 검증 실패 시 SDL 창 생성을 호출하지 않고 ValueError를 발생시키는지 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    with pytest.raises(ValueError):
        subsystem.create_display(options)

    assert not any(call[0] == "CreateWindow" for call in mock_sdl.calls)
    assert subsystem.display_count == 0


def test_create_display_builds_flags_and_sets_position(mock_sdl: MockSDL) -> None:
    """create_display의 플래그 조합, UTF-8 제목, 위치 설정 여부를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    options: DisplayOptions = DisplayOptions(
        caption="테스트 창",
        width=1024,
        height=768,
        resizable=False,
        position=(100, 200),
        bordered=False,
        always_on_top=True,
        show_mode=DisplayShowMode.HIDDEN,
    )
    window: Display = subsystem.create_display(options)

    expected_flags: int = mock_sdl.WINDOW_HIDDEN | mock_sdl.WINDOW_BORDERLESS | mock_sdl.WINDOW_ALWAYS_ON_TOP
    create_call: tuple[str, ...] = next(call for call in mock_sdl.calls if call[0] == "CreateWindow")
    assert create_call == ("CreateWindow", "테스트 창", "1024", "768", str(expected_flags))
    assert ("SetWindowPosition", "100", "200") in mock_sdl.calls
    assert not any(call[0] == "ShowWindow" for call in mock_sdl.calls)
    assert window.position == (100, 200)

    mock_sdl.calls.clear()
    subsystem.create_display(DisplayOptions(resizable=True, position=None, show_mode=DisplayShowMode.HIDDEN))
    default_create: tuple[str, ...] = next(call for call in mock_sdl.calls if call[0] == "CreateWindow")
    assert int(default_create[4]) == (mock_sdl.WINDOW_HIDDEN | mock_sdl.WINDOW_RESIZABLE)
    assert not any(call[0] == "SetWindowPosition" for call in mock_sdl.calls)


@pytest.mark.parametrize(
    ("show_mode", "expected_calls"),
    [
        (DisplayShowMode.HIDDEN, []),
        (DisplayShowMode.NORMAL, ["ShowWindow"]),
        (DisplayShowMode.MINIMIZED, ["ShowWindow", "MinimizeWindow"]),
        (DisplayShowMode.MAXIMIZED, ["ShowWindow", "MaximizeWindow"]),
        (DisplayShowMode.FULLSCREEN, ["ShowWindow", "SetWindowFullscreen"]),
    ],
)
def test_create_display_applies_show_mode(
    mock_sdl: MockSDL,
    show_mode: DisplayShowMode,
    expected_calls: list[str],
) -> None:
    """각 DisplayShowMode에 맞는 SDL 표시 호출 순서를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    subsystem.create_display(DisplayOptions(show_mode=show_mode))

    mode_names: set[str] = {"ShowWindow", "MinimizeWindow", "MaximizeWindow", "SetWindowFullscreen"}
    actual_calls: list[str] = [call[0] for call in mock_sdl.calls if call[0] in mode_names]
    assert actual_calls == expected_calls


def test_create_display_rolls_back_on_create_and_display_init_failure(mock_sdl: MockSDL) -> None:
    """CreateWindow 실패 및 Display 초기화 실패 시 롤백과 미등록 상태를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    mock_sdl.results["CreateWindow"] = False
    with pytest.raises(RuntimeError, match="SDL 창 생성"):
        subsystem.create_display()
    assert subsystem.display_count == 0

    mock_sdl.results["CreateWindow"] = True
    mock_sdl.window_id_override = 0
    mock_sdl.calls.clear()
    with pytest.raises(RuntimeError, match="SDL 창 식별자"):
        subsystem.create_display()
    assert any(call[0] == "DestroyWindow" for call in mock_sdl.calls)
    assert subsystem.display_count == 0


@pytest.mark.parametrize(
    ("show_mode", "failing_api", "options_position"),
    [
        (DisplayShowMode.NORMAL, "SetWindowPosition", (1, 2)),
        (DisplayShowMode.NORMAL, "ShowWindow", None),
        (DisplayShowMode.MINIMIZED, "MinimizeWindow", None),
        (DisplayShowMode.MAXIMIZED, "MaximizeWindow", None),
        (DisplayShowMode.FULLSCREEN, "SetWindowFullscreen", None),
    ],
)
def test_create_display_rolls_back_on_post_create_failure(
    mock_sdl: MockSDL,
    show_mode: DisplayShowMode,
    failing_api: str,
    options_position: tuple[int, int] | None,
) -> None:
    """창 생성 이후 위치·표시 단계 실패 시 DestroyWindow 롤백과 미등록 상태를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    mock_sdl.results[failing_api] = False

    with pytest.raises(RuntimeError):
        subsystem.create_display(DisplayOptions(position=options_position, show_mode=show_mode))

    assert any(call[0] == "DestroyWindow" for call in mock_sdl.calls)
    assert subsystem.display_count == 0


def test_lookup_validity_and_destroy_display(mock_sdl: MockSDL) -> None:
    """창 목록 조회, 유효성 판정, 동일 ID 다른 인스턴스 구분, 파괴 예외 처리를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    first: Display = subsystem.create_display(DisplayOptions(caption="one"))
    second: Display = subsystem.create_display(DisplayOptions(caption="two"))

    assert subsystem.display_count == 2
    assert subsystem.displays == (first, second)
    assert subsystem.get_display(0) is first
    assert subsystem.get_display(1) is second
    assert subsystem.get_display(-1) is None
    assert subsystem.get_display(2) is None
    assert subsystem.find_display_by_id(first.id) is first
    assert subsystem.find_display_by_id(999) is None

    assert subsystem.is_display_valid(first) is True
    assert subsystem.is_display_valid(first.id) is True
    assert subsystem.is_display_valid(999) is False

    impostor_handle: object = mock_sdl.add_window(window_id=first.id)
    impostor: Display = Display(cast(Any, impostor_handle))
    assert subsystem.is_display_valid(impostor) is False
    assert subsystem.destroy_display(impostor) is False
    assert subsystem.is_display_valid(first) is True

    assert subsystem.destroy_display(first) is True
    assert subsystem.is_display_valid(first) is False
    assert subsystem.is_display_valid(first.id) is False
    assert subsystem.destroy_display(first.id) is False
    assert subsystem.display_count == 1

    # _close에서 예외가 발생해도 등록 해제는 보장되어야 합니다.
    mock_sdl.destroy_window_error = RuntimeError("파괴 실패")
    with pytest.raises(RuntimeError, match="파괴 실패"):
        subsystem.destroy_display(second.id)
    assert subsystem.display_count == 0


def test_on_post_tick_closes_requested_windows_and_returns_success_when_empty(
    mock_sdl: MockSDL,
    context: SystemContext,
) -> None:
    """on_post_tick의 일부 닫기(CONTINUE)와 전체 닫기(SUCCESS) 전환을 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    assert subsystem.on_post_tick(context) is SystemStatus.CONTINUE

    first: Display = subsystem.create_display(DisplayOptions(caption="one"))
    second: Display = subsystem.create_display(DisplayOptions(caption="two"))
    assert subsystem.on_post_tick(context) is SystemStatus.CONTINUE
    assert subsystem.display_count == 2

    first.should_close = True
    assert subsystem.on_post_tick(context) is SystemStatus.CONTINUE
    assert subsystem.is_display_valid(first) is False
    assert subsystem.is_display_valid(second) is True

    second.should_close = True
    assert subsystem.on_post_tick(context) is SystemStatus.SUCCESS
    assert subsystem.display_count == 0


def test_on_shutdown_destroys_all_windows_and_quits_video(mock_sdl: MockSDL, context: SystemContext) -> None:
    """on_shutdown이 모든 창을 파괴한 뒤 SDL 비디오 서브시스템을 종료하는지 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    subsystem.create_display(DisplayOptions(caption="one"))
    subsystem.create_display(DisplayOptions(caption="two"))
    mock_sdl.calls.clear()

    subsystem.on_shutdown(context)
    assert subsystem.display_count == 0
    destroy_indices: list[int] = [index for index, call in enumerate(mock_sdl.calls) if call[0] == "DestroyWindow"]
    quit_index: int = next(
        index for index, call in enumerate(mock_sdl.calls) if call == ("QuitSubSystem", str(mock_sdl.INIT_VIDEO))
    )
    assert len(destroy_indices) == 2
    assert max(destroy_indices) < quit_index
