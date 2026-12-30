"""DisplaySubsystem의 창 생성·롤백·조회·파괴 및 생명주기를 검증합니다."""

from __future__ import annotations

from typing import Any, cast

import pytest

from anaheim.core import App, Engine, SystemContext, SystemStatus
from anaheim.platform import Display, DisplayOptions, DisplayShowMode, DisplaySubsystem

from .conftest import MockGLFW


@pytest.fixture
def context() -> SystemContext:
    """테스트용 실행 컨텍스트를 생성합니다."""
    return SystemContext(Engine(), App())


def test_default_priority_and_startup(mock_glfw: MockGLFW, context: SystemContext) -> None:
    """기본 우선순위(10)와 on_startup 성공·실패 처리를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    assert subsystem.priority == 10

    assert subsystem.on_startup(context) is SystemStatus.CONTINUE
    assert ("init",) in mock_glfw.calls

    mock_glfw.failures.add("init")
    with pytest.raises(RuntimeError, match="GLFW 초기화"):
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
def test_create_display_validates_options_before_glfw_call(mock_glfw: MockGLFW, options: DisplayOptions) -> None:
    """옵션 검증 실패 시 GLFW 창 생성을 호출하지 않고 ValueError를 발생시키는지 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    with pytest.raises(ValueError):
        subsystem.create_display(options)

    assert not any(call[0] == "create_window" for call in mock_glfw.calls)
    assert subsystem.display_count == 0


def test_create_display_sets_hints_and_position(mock_glfw: MockGLFW) -> None:
    """create_display의 창 힌트, 제목, 위치 설정 여부를 검증합니다."""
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

    assert mock_glfw.hints == {
        mock_glfw.CLIENT_API: mock_glfw.NO_API,
        mock_glfw.VISIBLE: 0,
        mock_glfw.AUTO_ICONIFY: 0,
        mock_glfw.RESIZABLE: 0,
        mock_glfw.DECORATED: 0,
        mock_glfw.FLOATING: 1,
    }
    assert ("create_window", "테스트 창", "1024", "768") in mock_glfw.calls
    assert ("set_window_pos", "100", "200") in mock_glfw.calls
    assert not any(call[0] == "show_window" for call in mock_glfw.calls)
    assert window.position == (100, 200)

    mock_glfw.calls.clear()
    subsystem.create_display(DisplayOptions(resizable=True, position=None, show_mode=DisplayShowMode.HIDDEN))
    assert mock_glfw.hints[mock_glfw.RESIZABLE] == 1
    assert mock_glfw.hints[mock_glfw.DECORATED] == 1
    assert mock_glfw.hints[mock_glfw.FLOATING] == 0
    assert not any(call[0] == "set_window_pos" for call in mock_glfw.calls)


@pytest.mark.parametrize(
    ("show_mode", "expected_calls"),
    [
        (DisplayShowMode.HIDDEN, []),
        (DisplayShowMode.NORMAL, ["show_window"]),
        (DisplayShowMode.MINIMIZED, ["show_window", "iconify_window"]),
        (DisplayShowMode.MAXIMIZED, ["show_window", "maximize_window"]),
        (DisplayShowMode.FULLSCREEN, ["show_window", "set_window_monitor"]),
    ],
)
def test_create_display_applies_show_mode(
    mock_glfw: MockGLFW,
    show_mode: DisplayShowMode,
    expected_calls: list[str],
) -> None:
    """각 DisplayShowMode에 맞는 GLFW 표시 호출 순서를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    subsystem.create_display(DisplayOptions(show_mode=show_mode))

    mode_names: set[str] = {"show_window", "iconify_window", "maximize_window", "set_window_monitor"}
    actual_calls: list[str] = [call[0] for call in mock_glfw.calls if call[0] in mode_names]
    assert actual_calls == expected_calls


def test_create_display_reports_create_failure(mock_glfw: MockGLFW) -> None:
    """창 생성 실패 시 RuntimeError 발생과 미등록 상태를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    mock_glfw.failures.add("create_window")
    with pytest.raises(RuntimeError, match="GLFW 창 생성.*mock glfw error"):
        subsystem.create_display()
    assert subsystem.display_count == 0


def test_fullscreen_uses_current_video_mode(mock_glfw: MockGLFW) -> None:
    """전체 화면 전환이 현재 모니터 모드를 쓰고, 모니터가 없으면 롤백하는지 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    options: DisplayOptions = DisplayOptions(show_mode=DisplayShowMode.FULLSCREEN)
    subsystem.create_display(options)
    assert ("set_window_monitor", "0", "0", "1920", "1080", "60") in mock_glfw.calls

    mock_glfw.monitor = None
    with pytest.raises(RuntimeError, match="모니터를 찾지 못했습니다"):
        subsystem.create_display(options)
    assert subsystem.display_count == 1


@pytest.mark.parametrize(
    ("show_mode", "failing_api", "options_position"),
    [
        (DisplayShowMode.NORMAL, "set_window_pos", (1, 2)),
        (DisplayShowMode.NORMAL, "show_window", None),
        (DisplayShowMode.MINIMIZED, "iconify_window", None),
        (DisplayShowMode.MAXIMIZED, "maximize_window", None),
        (DisplayShowMode.FULLSCREEN, "set_window_monitor", None),
    ],
)
def test_create_display_rolls_back_on_post_create_failure(
    mock_glfw: MockGLFW,
    show_mode: DisplayShowMode,
    failing_api: str,
    options_position: tuple[int, int] | None,
) -> None:
    """창 생성 이후 위치·표시 단계 실패 시 destroy_window 롤백과 미등록 상태를 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    mock_glfw.failures.add(failing_api)

    with pytest.raises(RuntimeError):
        subsystem.create_display(DisplayOptions(position=options_position, show_mode=show_mode))

    assert any(call[0] == "destroy_window" for call in mock_glfw.calls)
    assert subsystem.display_count == 0


def test_lookup_validity_and_destroy_display(mock_glfw: MockGLFW) -> None:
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

    impostor: Display = Display(first.id, cast(Any, mock_glfw.add_window()))
    assert subsystem.is_display_valid(impostor) is False
    assert subsystem.destroy_display(impostor) is False
    assert subsystem.is_display_valid(first) is True

    assert subsystem.destroy_display(first) is True
    assert subsystem.is_display_valid(first) is False
    assert subsystem.is_display_valid(first.id) is False
    assert subsystem.destroy_display(first.id) is False
    assert subsystem.display_count == 1

    # _close에서 예외가 발생해도 등록 해제는 보장되어야 합니다.
    mock_glfw.destroy_window_error = RuntimeError("파괴 실패")
    with pytest.raises(RuntimeError, match="파괴 실패"):
        subsystem.destroy_display(second.id)
    assert subsystem.display_count == 0


def test_on_post_tick_closes_requested_windows_and_returns_success_when_empty(
    mock_glfw: MockGLFW,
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


def test_on_shutdown_destroys_all_windows_and_terminates_glfw(mock_glfw: MockGLFW, context: SystemContext) -> None:
    """on_shutdown이 모든 창을 파괴한 뒤 GLFW를 종료하는지 검증합니다."""
    subsystem: DisplaySubsystem = DisplaySubsystem()
    subsystem.create_display(DisplayOptions(caption="one"))
    subsystem.create_display(DisplayOptions(caption="two"))
    mock_glfw.calls.clear()

    subsystem.on_shutdown(context)
    assert subsystem.display_count == 0
    destroy_indices: list[int] = [index for index, call in enumerate(mock_glfw.calls) if call[0] == "destroy_window"]
    quit_index: int = next(
        index for index, call in enumerate(mock_glfw.calls) if call == ("terminate",)
    )
    assert len(destroy_indices) == 2
    assert max(destroy_indices) < quit_index
