"""Display 객체의 속성 조회·변경, 검증 및 종료 동작을 검증합니다."""

from __future__ import annotations

from typing import Any, cast

import pytest

from shanghai.platform import Display

from ..conftest import MockGLFW


def _make_display(mock_glfw: MockGLFW, **kwargs: Any) -> Display:
    """모의 창 핸들로 Display 인스턴스를 생성합니다."""
    handle: object = mock_glfw.add_window(**kwargs)
    return Display(1, cast(Any, handle))


def test_init_keeps_given_id(mock_glfw: MockGLFW) -> None:
    """전달받은 식별자와 닫기 요청 초기값을 검증합니다."""
    display: Display = Display(7, cast(Any, mock_glfw.add_window()))
    assert display.id == 7
    assert display.should_close is False


def test_should_close_property(mock_glfw: MockGLFW) -> None:
    """should_close 플래그 변경을 검증합니다."""
    display: Display = _make_display(mock_glfw)
    assert display.should_close is False

    display.should_close = True
    assert display.should_close is True


def test_caption_get_set_and_validation(mock_glfw: MockGLFW) -> None:
    """창 제목 조회·변경, None, 널 문자 및 실패 처리를 검증합니다."""
    display: Display = _make_display(mock_glfw, title="창 제목")
    assert display.caption == "창 제목"

    (window,) = mock_glfw.windows.values()
    window.title = None
    assert display.caption == ""

    display.caption = "새 제목"
    assert window.title == "새 제목"

    mock_glfw.calls.clear()
    with pytest.raises(ValueError, match="널 문자"):
        display.caption = "잘못된\0제목"
    assert not any(call[0] == "set_window_title" for call in mock_glfw.calls)

    mock_glfw.failures.add("set_window_title")
    with pytest.raises(RuntimeError, match="창 제목 변경.*mock glfw error"):
        display.caption = "실패 제목"


def test_position_get_set_and_errors(mock_glfw: MockGLFW) -> None:
    """창 위치 조회·변경 및 GLFW 실패 처리를 검증합니다."""
    display: Display = _make_display(mock_glfw, position=(120, 340))
    assert display.position == (120, 340)

    display.position = (50, 60)
    assert display.position == (50, 60)

    mock_glfw.failures.add("get_window_pos")
    with pytest.raises(RuntimeError, match="창 위치 조회"):
        _ = display.position

    mock_glfw.failures.add("set_window_pos")
    with pytest.raises(RuntimeError, match="창 위치 변경"):
        display.position = (1, 2)


@pytest.mark.parametrize(
    "invalid_size",
    [
        (0, 100),
        (100, 0),
        (-1, 100),
        (100, -10),
        (Display.MAX_WINDOW_SIZE + 1, 100),
        (100, Display.MAX_WINDOW_SIZE + 1),
    ],
)
def test_client_size_rejects_out_of_range_values(mock_glfw: MockGLFW, invalid_size: tuple[int, int]) -> None:
    """client_size 범위 이탈 입력 시 GLFW 호출 없이 ValueError가 발생하는지 검증합니다."""
    display: Display = _make_display(mock_glfw)
    mock_glfw.calls.clear()

    with pytest.raises(ValueError):
        display.client_size = invalid_size

    assert not any(call[0] == "set_window_size" for call in mock_glfw.calls)


def test_client_size_bounds_and_errors(mock_glfw: MockGLFW) -> None:
    """client_size 허용 경계값과 GLFW 실패 처리를 검증합니다."""
    display: Display = _make_display(mock_glfw, size=(640, 480))
    assert display.client_size == (640, 480)

    display.client_size = (1, Display.MAX_WINDOW_SIZE)
    assert display.client_size == (1, Display.MAX_WINDOW_SIZE)

    mock_glfw.failures.add("get_window_size")
    with pytest.raises(RuntimeError, match="클라이언트 크기 조회"):
        _ = display.client_size

    mock_glfw.failures.add("set_window_size")
    with pytest.raises(RuntimeError, match="클라이언트 크기 변경"):
        display.client_size = (800, 600)


def test_size_with_borders_and_borderless(mock_glfw: MockGLFW) -> None:
    """테두리 포함 외곽 크기 계산·역산과 무테두리 창 예외 처리를 검증합니다."""
    bordered_display: Display = _make_display(mock_glfw, size=(800, 600), frame=(8, 30, 8, 8))
    assert bordered_display.size == (816, 638)

    bordered_display.size = (1016, 738)
    assert bordered_display.client_size == (1000, 700)

    with pytest.raises(ValueError):
        bordered_display.size = (16, 38)

    mock_glfw.failures.add("get_window_frame_size")
    with pytest.raises(RuntimeError, match="창 장식 크기 조회"):
        _ = bordered_display.size

    borderless_display: Display = _make_display(
        mock_glfw,
        size=(800, 600),
        frame=(8, 30, 8, 8),
        attributes={mock_glfw.DECORATED: 0},
    )
    mock_glfw.calls.clear()
    assert borderless_display.size == (800, 600)
    borderless_display.size = (900, 700)
    assert borderless_display.client_size == (900, 700)
    assert not any(call[0] == "get_window_frame_size" for call in mock_glfw.calls)


def test_attribute_properties_get_set_and_errors(mock_glfw: MockGLFW) -> None:
    """bordered, resizable, always_on_top 속성 조회·변경과 변경 실패를 검증합니다."""
    display: Display = _make_display(mock_glfw, attributes={mock_glfw.FLOATING: 1})
    assert display.bordered is True
    assert display.resizable is True
    assert display.always_on_top is True
    assert display.minimized is False

    display.bordered = False
    display.resizable = False
    display.always_on_top = False
    assert display.bordered is False
    assert display.resizable is False
    assert display.always_on_top is False

    mock_glfw.failures.add("set_window_attrib")
    with pytest.raises(RuntimeError, match="창 장식 변경"):
        display.bordered = True
    with pytest.raises(RuntimeError, match="창 크기 조절 설정 변경"):
        display.resizable = True
    with pytest.raises(RuntimeError, match="창 위 고정 설정 변경"):
        display.always_on_top = True


def test_stale_error_is_not_reported(mock_glfw: MockGLFW) -> None:
    """이전 호출이 남긴 오류를 다음 작업의 실패로 처리하지 않는지 검증합니다."""
    display: Display = _make_display(mock_glfw)
    mock_glfw.failures.add("show_window")
    mock_glfw.show_window(object())
    assert display.client_size == (1280, 720)


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        (MockGLFW.PLATFORM_WIN32, {"window": 11}),
        (MockGLFW.PLATFORM_COCOA, {"window": 22}),
        (MockGLFW.PLATFORM_WAYLAND, {"platform": "wayland", "display": 33, "window": 34}),
        (MockGLFW.PLATFORM_X11, {"platform": "x11", "display": 44, "window": 45}),
    ],
)
def test_surface_info_matches_platform(mock_glfw: MockGLFW, platform: int, expected: dict[str, int | str]) -> None:
    """플랫폼별로 wgpu가 요구하는 창 핸들 정보를 만드는지 검증합니다."""
    display: Display = _make_display(mock_glfw)
    mock_glfw.platform = platform
    assert display._get_surface_info() == expected


def test_surface_info_rejects_unknown_platform(mock_glfw: MockGLFW) -> None:
    """지원하지 않는 플랫폼에서 RuntimeError가 발생하는지 검증합니다."""
    display: Display = _make_display(mock_glfw)
    mock_glfw.platform = 0
    with pytest.raises(RuntimeError, match="창 핸들을 가져올 수 없습니다"):
        display._get_surface_info()


def test_close_is_idempotent_and_blocks_subsequent_access(mock_glfw: MockGLFW) -> None:
    """_close 중복 호출 멱등성과 종료 후 속성 접근 차단을 검증합니다."""
    display: Display = _make_display(mock_glfw)
    mock_glfw.calls.clear()

    display._close()
    display._close()
    destroy_calls: list[tuple[str, ...]] = [call for call in mock_glfw.calls if call[0] == "destroy_window"]
    assert len(destroy_calls) == 1

    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        _ = display.caption
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        display.caption = "test"
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        _ = display.position
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        display.position = (0, 0)
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        _ = display.client_size
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        display.client_size = (100, 100)
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        _ = display.size
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        display.size = (100, 100)
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        _ = display.bordered
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        display.bordered = True
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        _ = display.resizable
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        display.resizable = True
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        _ = display.always_on_top
    with pytest.raises(RuntimeError, match="열려 있지 않습니다"):
        display.always_on_top = True
