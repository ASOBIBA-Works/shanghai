"""SDL3 호출 결과 확인 및 저수준 값 변환 헬퍼를 제공합니다."""

from __future__ import annotations

from . import _sdl3 as SDL


def _to_int(value: int | SDL.CDataInt) -> int:
    if isinstance(value, int):
        return value

    return int(value.value)


def _get_sdl_error() -> str:
    error: bytes | None = SDL.GetError()
    return error.decode("utf-8", errors="replace") if error is not None else ""


def _check_sdl_result(success: bool, operation: str) -> None:
    if success:
        return

    raise RuntimeError(f"{operation}에 실패했습니다. {_get_sdl_error()}")


def _get_window_surface_info(window: SDL.Window) -> dict[str, int | str]:
    # wgpu의 get_canvas_context가 요구하는 형식으로 운영체제별 창 핸들을 모읍니다.
    # SDL은 현재 비디오 드라이버에 해당하는 속성만 채우므로 값이 있는 속성으로 플랫폼을 구분합니다.
    properties: int = _to_int(SDL.GetWindowProperties(window))
    if not properties:
        raise RuntimeError(f"창 속성 조회에 실패했습니다. {_get_sdl_error()}")

    for name in (SDL.PROP_WINDOW_WIN32_HWND_POINTER, SDL.PROP_WINDOW_COCOA_WINDOW_POINTER):
        handle: int | None = SDL.GetPointerProperty(properties, name, None)
        if handle:
            return {"window": handle}

    wayland_display: int | None = SDL.GetPointerProperty(properties, SDL.PROP_WINDOW_WAYLAND_DISPLAY_POINTER, None)
    wayland_surface: int | None = SDL.GetPointerProperty(properties, SDL.PROP_WINDOW_WAYLAND_SURFACE_POINTER, None)
    if wayland_display and wayland_surface:
        return {"platform": "wayland", "display": wayland_display, "window": wayland_surface}

    x11_display: int | None = SDL.GetPointerProperty(properties, SDL.PROP_WINDOW_X11_DISPLAY_POINTER, None)
    x11_window: int = _to_int(SDL.GetNumberProperty(properties, SDL.PROP_WINDOW_X11_WINDOW_NUMBER, 0))
    if x11_display and x11_window:
        return {"platform": "x11", "display": x11_display, "window": x11_window}

    raise RuntimeError("현재 비디오 드라이버에서는 GPU 출력에 사용할 창 핸들을 가져올 수 없습니다.")
