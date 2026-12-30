"""창 객체와 생성 옵션, 상태 변경 기능을 제공합니다."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Final, cast

import glfw

if TYPE_CHECKING:
    from glfw import _GLFWwindowPointerT as GLFWWindow


class DisplayShowMode(Enum):
    """창의 초기 표시 상태를 정의합니다."""

    NORMAL = auto()
    """창을 일반 상태로 표시함을 의미합니다."""

    HIDDEN = auto()
    """창을 숨긴 상태로 생성함을 의미합니다."""

    MINIMIZED = auto()
    """창을 최소화 상태로 표시함을 의미합니다."""

    MAXIMIZED = auto()
    """창을 최대화 상태로 표시함을 의미합니다."""

    FULLSCREEN = auto()
    """창을 전체 화면 상태로 표시함을 의미합니다."""


@dataclass(frozen=True, slots=True)
class DisplayOptions:
    """창 생성 옵션을 정의합니다."""

    caption: str = "anaheim"
    """창 제목."""

    width: int = 1280
    """초기 클라이언트 영역 너비."""

    height: int = 720
    """초기 클라이언트 영역 높이."""

    resizable: bool = True
    """사용자의 창 크기 조절 허용 여부."""

    position: tuple[int, int] | None = None
    """초기 위치, 미지정 시 운영체제가 배치."""

    bordered: bool = True
    """창 테두리와 제목 표시줄의 사용 여부."""

    always_on_top: bool = False
    """창을 다른 일반 창 위에 유지할지 여부."""

    show_mode: DisplayShowMode = DisplayShowMode.NORMAL
    """초기 표시 상태."""


class Display:
    """창 서브시스템이 관리하는 창과 상태 변경 기능을 제공합니다."""

    MAX_WINDOW_SIZE: Final[int] = 2**31 - 1
    """창 너비와 높이의 최대 32비트 정수 한도."""

    def __init__(self, display_id: int, handle: GLFWWindow) -> None:
        """식별자와 GLFW 창 핸들을 받아 창 객체를 초기화합니다.

        Args:
            display_id: 창 서브시스템이 부여한 식별자
            handle: GLFW 창 핸들 포인터
        """
        self._display_id: int = display_id
        self._should_close: bool = False
        self._handle: GLFWWindow | None = handle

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
        handle: GLFWWindow = self._native_handle
        with _glfw_operation("창 제목 조회"):
            return glfw.get_window_title(handle) or ""

    @caption.setter
    def caption(self, value: str) -> None:
        handle: GLFWWindow = self._native_handle
        if "\0" in value:
            raise ValueError("창 제목에는 널 문자를 사용할 수 없습니다.")

        with _glfw_operation("창 제목 변경"):
            glfw.set_window_title(handle, value)

    @property
    def position(self) -> tuple[int, int]:
        """운영체제가 보고한 클라이언트 영역의 화면 좌표를 반환합니다."""
        handle: GLFWWindow = self._native_handle
        with _glfw_operation("창 위치 조회"):
            return glfw.get_window_pos(handle)

    @position.setter
    def position(self, value: tuple[int, int]) -> None:
        handle: GLFWWindow = self._native_handle
        with _glfw_operation("창 위치 변경"):
            glfw.set_window_pos(handle, *value)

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
        handle: GLFWWindow = self._native_handle
        with _glfw_operation("클라이언트 크기 조회"):
            return glfw.get_window_size(handle)

    @client_size.setter
    def client_size(self, value: tuple[int, int]) -> None:
        handle: GLFWWindow = self._native_handle
        width, height = value
        if not (0 < width <= Display.MAX_WINDOW_SIZE and 0 < height <= Display.MAX_WINDOW_SIZE):
            raise ValueError("창 너비와 높이는 양의 32비트 정수 범위에 있어야 합니다.")

        with _glfw_operation("클라이언트 크기 변경"):
            glfw.set_window_size(handle, width, height)

    @property
    def pixel_size(self) -> tuple[int, int]:
        """화면 배율이 반영된 클라이언트 영역의 실제 픽셀 크기를 반환합니다."""
        handle: GLFWWindow = self._native_handle
        with _glfw_operation("창 픽셀 크기 조회"):
            return glfw.get_framebuffer_size(handle)

    @property
    def minimized(self) -> bool:
        """창이 최소화되어 있는지 반환합니다."""
        return self._get_attribute(glfw.ICONIFIED)

    @property
    def bordered(self) -> bool:
        """테두리와 제목 표시줄의 사용 여부를 반환합니다."""
        return self._get_attribute(glfw.DECORATED)

    @bordered.setter
    def bordered(self, value: bool) -> None:
        self._set_attribute(glfw.DECORATED, value, "창 장식 변경")

    @property
    def resizable(self) -> bool:
        """사용자가 창 크기를 조절할 수 있는지 반환합니다."""
        return self._get_attribute(glfw.RESIZABLE)

    @resizable.setter
    def resizable(self, value: bool) -> None:
        self._set_attribute(glfw.RESIZABLE, value, "창 크기 조절 설정 변경")

    @property
    def always_on_top(self) -> bool:
        """창이 다른 일반 창 위에 유지되는지 반환합니다."""
        return self._get_attribute(glfw.FLOATING)

    @always_on_top.setter
    def always_on_top(self, value: bool) -> None:
        self._set_attribute(glfw.FLOATING, value, "창 위 고정 설정 변경")

    @property
    def _native_handle(self) -> GLFWWindow:
        if self._handle is None:
            raise RuntimeError("창이 열려 있지 않습니다.")

        return self._handle

    def _get_attribute(self, attribute: int) -> bool:
        handle: GLFWWindow = self._native_handle
        with _glfw_operation("창 속성 조회"):
            return bool(glfw.get_window_attrib(handle, attribute))

    def _set_attribute(self, attribute: int, value: bool, operation: str) -> None:
        handle: GLFWWindow = self._native_handle
        with _glfw_operation(operation):
            glfw.set_window_attrib(handle, attribute, int(value))

    def _get_surface_info(self) -> dict[str, int | str]:
        # wgpu의 get_canvas_context가 요구하는 형식으로 운영체제별 창 핸들을 모읍니다.
        # 네이티브 핸들 조회 함수는 해당 운영체제용 GLFW에만 있으므로 플랫폼을 먼저 구분합니다.
        handle: GLFWWindow = self._native_handle
        with _glfw_operation("창 핸들 조회"):
            match glfw.get_platform():
                case glfw.PLATFORM_WIN32:
                    return {"window": glfw.get_win32_window(handle)}
                case glfw.PLATFORM_COCOA:
                    return {"window": glfw.get_cocoa_window(handle)}
                case glfw.PLATFORM_WAYLAND:
                    return {
                        "platform": "wayland",
                        "display": glfw.get_wayland_display(),
                        "window": glfw.get_wayland_window(handle),
                    }
                case glfw.PLATFORM_X11:
                    return {"platform": "x11", "display": glfw.get_x11_display(), "window": glfw.get_x11_window(handle)}

        raise RuntimeError("현재 플랫폼에서는 GPU 출력에 사용할 창 핸들을 가져올 수 없습니다.")

    def _get_border_size(self) -> tuple[int, int]:
        handle: GLFWWindow = self._native_handle
        if not self.bordered:
            return 0, 0

        with _glfw_operation("창 장식 크기 조회"):
            left, top, right, bottom = glfw.get_window_frame_size(handle)

        return left + right, top + bottom

    def _close(self) -> None:
        handle: GLFWWindow | None = self._handle
        if handle is None:
            return

        glfw.destroy_window(handle)
        self._handle = None


def _get_glfw_error() -> str:
    # 타입 스텁은 설명을 str로 선언하지만 실제로는 bytes 또는 None을 반환합니다.
    code, description = cast(tuple[int, bytes | None], glfw.get_error())
    if not code:
        return ""

    message: str = description.decode("utf-8", errors="replace") if description is not None else ""
    return f"({code:#x}) {message}"


@contextmanager
def _glfw_operation(operation: str) -> Iterator[None]:
    # GLFW 함수는 실패를 반환값으로 알리지 않으므로, 이전 오류를 비운 뒤 새로 기록된 오류가 있는지 확인합니다.
    glfw.get_error()
    yield

    error: str = _get_glfw_error()
    if error:
        raise RuntimeError(f"{operation}에 실패했습니다. {error}")
