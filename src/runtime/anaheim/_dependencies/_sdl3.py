"""SDL3 바인딩을 지연 로드하고 내부 이름을 연결합니다."""

from __future__ import annotations

from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Protocol


class Window:
    """SDL3 창 포인터를 나타내는 불투명 정적 타입."""


class CDataInt(Protocol):
    """ctypes 단순 정수 래퍼 객체의 최소 계약."""

    value: int


class WindowEvent(Protocol):
    """SDL 창 이벤트 필드의 최소 계약."""

    windowID: int | CDataInt
    data1: int
    data2: int


class Event(Protocol):
    """SDL 이벤트 구조체의 최소 계약."""

    type: int | CDataInt
    window: WindowEvent


_SDL_NAMES: frozenset[str] = frozenset(
    {
        "EVENT_QUIT",
        "EVENT_WINDOW_FIRST",
        "EVENT_WINDOW_LAST",
        "EVENT_WINDOW_CLOSE_REQUESTED",
        "EVENT_WINDOW_FOCUS_GAINED",
        "EVENT_WINDOW_FOCUS_LOST",
        "EVENT_WINDOW_MOVED",
        "EVENT_WINDOW_RESIZED",
        "INIT_VIDEO",
        "WINDOW_HIDDEN",
        "WINDOW_RESIZABLE",
        "WINDOW_BORDERLESS",
        "WINDOW_ALWAYS_ON_TOP",
        "WINDOW_MINIMIZED",
        "PROP_WINDOW_COCOA_WINDOW_POINTER",
        "PROP_WINDOW_WAYLAND_DISPLAY_POINTER",
        "PROP_WINDOW_WAYLAND_SURFACE_POINTER",
        "PROP_WINDOW_WIN32_HWND_POINTER",
        "PROP_WINDOW_X11_DISPLAY_POINTER",
        "PROP_WINDOW_X11_WINDOW_NUMBER",
        "InitSubSystem",
        "QuitSubSystem",
        "GetError",
        "PollEvent",
        "CreateWindow",
        "DestroyWindow",
        "GetWindowID",
        "GetWindowTitle",
        "SetWindowTitle",
        "GetWindowPosition",
        "SetWindowPosition",
        "GetWindowSize",
        "SetWindowSize",
        "GetWindowBordersSize",
        "GetWindowFlags",
        "GetWindowProperties",
        "GetWindowSizeInPixels",
        "GetPointerProperty",
        "GetNumberProperty",
        "SetWindowBordered",
        "SetWindowResizable",
        "SetWindowAlwaysOnTop",
        "ShowWindow",
        "MinimizeWindow",
        "MaximizeWindow",
        "SetWindowFullscreen",
    }
)


@cache
def _load() -> ModuleType:
    return import_module("sdl3")


def __getattr__(name: str) -> object:
    value: object
    if name == "CreateEvent":
        value = _load().SDL_Event
    elif name in _SDL_NAMES:
        value = getattr(_load(), f"SDL_{name}")
    else:
        raise AttributeError(f"지원하지 않는 SDL3 이름입니다. {name}")

    globals()[name] = value
    return value
