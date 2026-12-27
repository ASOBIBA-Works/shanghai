"""Display 객체의 속성 조회·변경, 검증 및 종료 동작을 검증합니다."""

from __future__ import annotations

from typing import Any, cast

import pytest

from anaheim.platform import Display

from .conftest import MockCDataInt, MockSDL


def _make_display(mock_sdl: MockSDL, **kwargs: Any) -> Display:
    """모의 창 핸들로 Display 인스턴스를 생성합니다."""
    handle: object = mock_sdl.add_window(**kwargs)
    return Display(cast(Any, handle))


def test_init_supports_int_and_cdata_int_and_rejects_zero(mock_sdl: MockSDL) -> None:
    """GetWindowID 반환 형식(int, CDataInt)과 0 실패 처리를 검증합니다."""
    int_display: Display = _make_display(mock_sdl, window_id=7)
    assert int_display.id == 7
    assert int_display.should_close is False

    cdata_display: Display = _make_display(mock_sdl, window_id=MockCDataInt(42))
    assert cdata_display.id == 42

    mock_sdl.error_message = b"no id"
    invalid_handle: object = mock_sdl.add_window(window_id=0)
    with pytest.raises(RuntimeError, match="no id"):
        Display(cast(Any, invalid_handle))


def test_should_close_property(mock_sdl: MockSDL) -> None:
    """should_close 플래그 변경을 검증합니다."""
    display: Display = _make_display(mock_sdl)
    assert display.should_close is False

    display.should_close = True
    assert display.should_close is True


def test_caption_get_set_and_validation(mock_sdl: MockSDL) -> None:
    """창 제목 UTF-8 디코딩·인코딩, None, 손상 바이트, 널 문자 및 실패 처리를 검증합니다."""
    display: Display = _make_display(mock_sdl, title="창 제목".encode())
    assert display.caption == "창 제목"

    handle: object = next(iter(mock_sdl.windows))
    mock_sdl.windows[handle].title = None
    assert display.caption == ""

    mock_sdl.windows[handle].title = b"\xffabc"
    assert display.caption == "\ufffdabc"

    display.caption = "새 제목"
    assert mock_sdl.windows[handle].title == "새 제목".encode()

    mock_sdl.calls.clear()
    with pytest.raises(ValueError, match="널 문자"):
        display.caption = "잘못된\0제목"
    assert not any(call[0] == "SetWindowTitle" for call in mock_sdl.calls)

    mock_sdl.results["SetWindowTitle"] = False
    with pytest.raises(RuntimeError, match="창 제목 변경"):
        display.caption = "실패 제목"


def test_position_get_set_and_errors(mock_sdl: MockSDL) -> None:
    """창 위치 조회·변경 및 SDL 실패 처리를 검증합니다."""
    display: Display = _make_display(mock_sdl, position=(120, 340))
    assert display.position == (120, 340)

    display.position = (50, 60)
    assert display.position == (50, 60)

    mock_sdl.results["GetWindowPosition"] = False
    with pytest.raises(RuntimeError, match="창 위치 조회"):
        _ = display.position

    mock_sdl.results["SetWindowPosition"] = False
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
def test_client_size_rejects_out_of_range_values(mock_sdl: MockSDL, invalid_size: tuple[int, int]) -> None:
    """client_size 범위 이탈 입력 시 SDL 호출 없이 ValueError가 발생하는지 검증합니다."""
    display: Display = _make_display(mock_sdl)
    mock_sdl.calls.clear()

    with pytest.raises(ValueError):
        display.client_size = invalid_size

    assert not any(call[0] == "SetWindowSize" for call in mock_sdl.calls)


def test_client_size_bounds_and_errors(mock_sdl: MockSDL) -> None:
    """client_size 허용 경계값과 SDL 실패 처리를 검증합니다."""
    display: Display = _make_display(mock_sdl, size=(640, 480))
    assert display.client_size == (640, 480)

    display.client_size = (1, Display.MAX_WINDOW_SIZE)
    assert display.client_size == (1, Display.MAX_WINDOW_SIZE)

    mock_sdl.results["GetWindowSize"] = False
    with pytest.raises(RuntimeError, match="클라이언트 크기 조회"):
        _ = display.client_size

    mock_sdl.results["SetWindowSize"] = False
    with pytest.raises(RuntimeError, match="클라이언트 크기 변경"):
        display.client_size = (800, 600)


def test_size_with_borders_and_borderless(mock_sdl: MockSDL) -> None:
    """테두리 포함 외곽 크기 계산·역산과 무테두리 창 예외 처리를 검증합니다."""
    bordered_display: Display = _make_display(mock_sdl, size=(800, 600), borders=(30, 8, 8, 8), flags=0)
    assert bordered_display.size == (816, 638)

    bordered_display.size = (1016, 738)
    assert bordered_display.client_size == (1000, 700)

    with pytest.raises(ValueError):
        bordered_display.size = (16, 38)

    mock_sdl.results["GetWindowBordersSize"] = False
    with pytest.raises(RuntimeError, match="창 장식 크기 조회"):
        _ = bordered_display.size

    borderless_display: Display = _make_display(
        mock_sdl,
        size=(800, 600),
        borders=(30, 8, 8, 8),
        flags=mock_sdl.WINDOW_BORDERLESS,
    )
    mock_sdl.calls.clear()
    assert borderless_display.size == (800, 600)
    borderless_display.size = (900, 700)
    assert borderless_display.client_size == (900, 700)
    assert not any(call[0] == "GetWindowBordersSize" for call in mock_sdl.calls)


def test_flag_properties_get_set_and_errors(mock_sdl: MockSDL) -> None:
    """bordered, resizable, always_on_top 플래그 판정과 변경 실패를 검증합니다."""
    initial_flags: int = mock_sdl.WINDOW_RESIZABLE | mock_sdl.WINDOW_ALWAYS_ON_TOP
    display: Display = _make_display(mock_sdl, flags=MockCDataInt(initial_flags))
    assert display.bordered is True
    assert display.resizable is True
    assert display.always_on_top is True

    display.bordered = False
    display.resizable = False
    display.always_on_top = False
    assert display.bordered is False
    assert display.resizable is False
    assert display.always_on_top is False

    mock_sdl.results["SetWindowBordered"] = False
    with pytest.raises(RuntimeError, match="창 장식 변경"):
        display.bordered = True

    mock_sdl.results["SetWindowResizable"] = False
    with pytest.raises(RuntimeError, match="창 크기 조절 설정 변경"):
        display.resizable = True

    mock_sdl.results["SetWindowAlwaysOnTop"] = False
    with pytest.raises(RuntimeError, match="창 위 고정 설정 변경"):
        display.always_on_top = True


def test_close_is_idempotent_and_blocks_subsequent_access(mock_sdl: MockSDL) -> None:
    """_close 중복 호출 멱등성과 종료 후 속성 접근 차단을 검증합니다."""
    display: Display = _make_display(mock_sdl)
    mock_sdl.calls.clear()

    display._close()
    display._close()
    destroy_calls: list[tuple[str, ...]] = [call for call in mock_sdl.calls if call[0] == "DestroyWindow"]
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
