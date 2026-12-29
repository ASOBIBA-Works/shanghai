"""창 객체와 상태 변경 기능을 제공합니다."""

from __future__ import annotations

from ctypes import byref, c_int
from typing import Final

from .._dependencies import SDL
from .._dependencies._sdl3_helpers import _check_sdl_result, _get_sdl_error, _get_window_surface_info, _to_int


class Display:
    """창 서브시스템이 관리하는 창과 상태 변경 기능을 제공합니다."""

    MAX_WINDOW_SIZE: Final[int] = 2**31 - 1
    """창 너비와 높이의 최대 32비트 정수 한도."""

    def __init__(self, handle: SDL.Window) -> None:
        """SDL3 창 핸들을 받아 창 객체를 초기화합니다.

        Args:
            handle: SDL3 창 핸들 포인터

        Raises:
            RuntimeError: SDL 창 식별자를 가져오지 못한 경우
        """
        display_id: int = _to_int(SDL.GetWindowID(handle))
        if not display_id:
            raise RuntimeError(f"SDL 창 식별자를 가져오지 못했습니다. {_get_sdl_error()}")

        self._display_id: int = display_id
        self._should_close: bool = False
        self._handle: SDL.Window | None = handle

    @property
    def id(self) -> int:
        """창의 식별자를 반환합니다."""
        return self._display_id

    @property
    def should_close(self) -> bool:
        """사용자가 창 닫기를 요청했는지 반환합니다."""
        return self._should_close

    @should_close.setter
    def should_close(self, value: bool) -> None:
        self._should_close = value

    @property
    def caption(self) -> str:
        """현재 창 제목을 반환합니다."""
        handle: SDL.Window = self._native_handle
        title: bytes | None = SDL.GetWindowTitle(handle)
        return title.decode("utf-8", errors="replace") if title is not None else ""

    @caption.setter
    def caption(self, value: str) -> None:
        handle: SDL.Window = self._native_handle
        if "\0" in value:
            raise ValueError("창 제목에는 널 문자를 사용할 수 없습니다.")

        _check_sdl_result(SDL.SetWindowTitle(handle, value.encode("utf-8")), "창 제목 변경")

    @property
    def position(self) -> tuple[int, int]:
        """운영체제가 보고한 창 위치를 반환합니다."""
        handle: SDL.Window = self._native_handle
        x: c_int = c_int()
        y: c_int = c_int()
        _check_sdl_result(SDL.GetWindowPosition(handle, byref(x), byref(y)), "창 위치 조회")
        return x.value, y.value

    @position.setter
    def position(self, value: tuple[int, int]) -> None:
        handle: SDL.Window = self._native_handle
        _check_sdl_result(SDL.SetWindowPosition(handle, *value), "창 위치 변경")

    @property
    def size(self) -> tuple[int, int]:
        """창 장식을 포함한 외곽 크기를 반환합니다."""
        width, height = self.client_size
        border_width, border_height = self._get_border_size()
        return width + border_width, height + border_height

    @size.setter
    def size(self, value: tuple[int, int]) -> None:
        width, height = value
        border_width, border_height = self._get_border_size()
        self.client_size = width - border_width, height - border_height

    @property
    def client_size(self) -> tuple[int, int]:
        """창 장식을 제외한 클라이언트 영역 크기를 반환합니다."""
        handle: SDL.Window = self._native_handle
        width: c_int = c_int()
        height: c_int = c_int()
        success: bool = SDL.GetWindowSize(handle, byref(width), byref(height))
        _check_sdl_result(success, "클라이언트 크기 조회")
        return width.value, height.value

    @client_size.setter
    def client_size(self, value: tuple[int, int]) -> None:
        handle: SDL.Window = self._native_handle
        width, height = value
        if not (0 < width <= Display.MAX_WINDOW_SIZE and 0 < height <= Display.MAX_WINDOW_SIZE):
            raise ValueError("창 너비와 높이는 양의 32비트 정수 범위에 있어야 합니다.")

        _check_sdl_result(SDL.SetWindowSize(handle, width, height), "클라이언트 크기 변경")

    @property
    def pixel_size(self) -> tuple[int, int]:
        """화면 배율이 반영된 클라이언트 영역의 실제 픽셀 크기를 반환합니다."""
        handle: SDL.Window = self._native_handle
        width: c_int = c_int()
        height: c_int = c_int()
        success: bool = SDL.GetWindowSizeInPixels(handle, byref(width), byref(height))
        _check_sdl_result(success, "창 픽셀 크기 조회")
        return width.value, height.value

    @property
    def minimized(self) -> bool:
        """창이 최소화되어 있는지 반환합니다."""
        handle: SDL.Window = self._native_handle
        return bool(_to_int(SDL.GetWindowFlags(handle)) & SDL.WINDOW_MINIMIZED)

    @property
    def bordered(self) -> bool:
        """테두리와 제목 표시줄의 사용 여부를 반환합니다."""
        handle: SDL.Window = self._native_handle
        return not bool(_to_int(SDL.GetWindowFlags(handle)) & SDL.WINDOW_BORDERLESS)

    @bordered.setter
    def bordered(self, value: bool) -> None:
        handle: SDL.Window = self._native_handle
        _check_sdl_result(SDL.SetWindowBordered(handle, value), "창 장식 변경")

    @property
    def resizable(self) -> bool:
        """사용자가 창 크기를 조절할 수 있는지 반환합니다."""
        handle: SDL.Window = self._native_handle
        return bool(_to_int(SDL.GetWindowFlags(handle)) & SDL.WINDOW_RESIZABLE)

    @resizable.setter
    def resizable(self, value: bool) -> None:
        handle: SDL.Window = self._native_handle
        _check_sdl_result(SDL.SetWindowResizable(handle, value), "창 크기 조절 설정 변경")

    @property
    def always_on_top(self) -> bool:
        """창이 다른 일반 창 위에 유지되는지 반환합니다."""
        handle: SDL.Window = self._native_handle
        return bool(_to_int(SDL.GetWindowFlags(handle)) & SDL.WINDOW_ALWAYS_ON_TOP)

    @always_on_top.setter
    def always_on_top(self, value: bool) -> None:
        handle: SDL.Window = self._native_handle
        _check_sdl_result(SDL.SetWindowAlwaysOnTop(handle, value), "창 위 고정 설정 변경")

    @property
    def _native_handle(self) -> SDL.Window:
        if self._handle is None:
            raise RuntimeError("창이 열려 있지 않습니다.")

        return self._handle

    def _get_surface_info(self) -> dict[str, int | str]:
        return _get_window_surface_info(self._native_handle)

    def _get_border_size(self) -> tuple[int, int]:
        handle: SDL.Window = self._native_handle
        if _to_int(SDL.GetWindowFlags(handle)) & SDL.WINDOW_BORDERLESS:
            return 0, 0

        top: c_int = c_int()
        left: c_int = c_int()
        bottom: c_int = c_int()
        right: c_int = c_int()
        success: bool = SDL.GetWindowBordersSize(handle, byref(top), byref(left), byref(bottom), byref(right))
        _check_sdl_result(success, "창 장식 크기 조회")
        return left.value + right.value, top.value + bottom.value

    def _close(self) -> None:
        handle: SDL.Window | None = self._handle
        if handle is None:
            return

        SDL.DestroyWindow(handle)
        self._handle = None
