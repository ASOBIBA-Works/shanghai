"""런타임 테스트에서 공유하는 모의 GLFW와 GPU 장치 픽스처를 제공합니다."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace

import glfw
import pytest
import wgpu

from shanghai.graphics import GPUDevice, GPUDeviceOptions, RenderSubsystem
from shanghai.platform import display as display_module
from shanghai.platform import display_subsystem as display_subsystem_module
from shanghai.platform import event_subsystem as event_subsystem_module
from shanghai.platform import input_subsystem as input_subsystem_module

from .gpu_helpers import GPUTester

_GPU_BACKENDS: dict[str, tuple[str, ...]] = {"win32": ("Vulkan", "D3D12"), "darwin": ("Metal",)}
"""운영체제별로 검증할 wgpu 백엔드 이름이며, 목록에 없으면 Vulkan만 검증합니다."""


@dataclass(slots=True)
class MockWindowState:
    """모의 GLFW 창 하나의 내부 상태를 보관합니다."""

    title: str | None = "shanghai"
    """현재 창 제목."""

    position: tuple[int, int] = (10, 20)
    """현재 창 좌표."""

    size: tuple[int, int] = (1280, 720)
    """현재 클라이언트 영역 크기."""

    frame: tuple[int, int, int, int] = (8, 30, 8, 8)
    """좌, 상, 우, 하 장식 두께."""

    attributes: dict[int, int] = field(default_factory=dict)
    """창 속성별 현재 값."""

    callbacks: dict[str, Callable[..., None]] = field(default_factory=dict)
    """이벤트 종류별로 등록된 콜백."""

    pressed_keys: set[int] = field(default_factory=set)
    """눌려 있는 GLFW 키."""

    pressed_buttons: set[int] = field(default_factory=set)
    """눌려 있는 GLFW 마우스 버튼."""

    cursor_position: tuple[float, float] = (0.0, 0.0)
    """클라이언트 영역 기준 커서 좌표."""

    cursor_mode: int = glfw.CURSOR_NORMAL
    """현재 커서 모드."""


class MockGLFW:
    """플랫폼 계층 단위 테스트용 모의 GLFW 모듈을 제공합니다."""

    FALSE: int = glfw.FALSE
    CLIENT_API: int = glfw.CLIENT_API
    NO_API: int = glfw.NO_API
    VISIBLE: int = glfw.VISIBLE
    AUTO_ICONIFY: int = glfw.AUTO_ICONIFY
    FOCUSED: int = glfw.FOCUSED
    ICONIFIED: int = glfw.ICONIFIED
    RESIZABLE: int = glfw.RESIZABLE
    DECORATED: int = glfw.DECORATED
    FLOATING: int = glfw.FLOATING
    PRESS: int = glfw.PRESS
    CURSOR: int = glfw.CURSOR
    CURSOR_NORMAL: int = glfw.CURSOR_NORMAL
    CURSOR_DISABLED: int = glfw.CURSOR_DISABLED
    PLATFORM_WIN32: int = glfw.PLATFORM_WIN32
    PLATFORM_COCOA: int = glfw.PLATFORM_COCOA
    PLATFORM_WAYLAND: int = glfw.PLATFORM_WAYLAND
    PLATFORM_X11: int = glfw.PLATFORM_X11

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.windows: dict[object, MockWindowState] = {}
        self.hints: dict[int, int] = {}
        self.failures: set[str] = set()
        self.pending_events: list[Callable[[], None]] = []
        self.platform: int = glfw.PLATFORM_WIN32
        self.monitor: object | None = object()
        self.destroy_window_error: BaseException | None = None
        self._error: tuple[int, bytes | None] = (0, None)

    def add_window(
        self,
        *,
        title: str | None = "shanghai",
        position: tuple[int, int] = (10, 20),
        size: tuple[int, int] = (1280, 720),
        frame: tuple[int, int, int, int] = (8, 30, 8, 8),
        attributes: dict[int, int] | None = None,
    ) -> object:
        """테스트용 모의 창 핸들을 등록하고 반환합니다."""
        handle: object = object()
        merged: dict[int, int] = {
            self.FOCUSED: 0,
            self.ICONIFIED: 0,
            self.RESIZABLE: 1,
            self.DECORATED: 1,
            self.FLOATING: 0,
        }
        merged.update(attributes or {})
        self.windows[handle] = MockWindowState(title, position, size, frame, merged)
        return handle

    def emit(self, handle: object, kind: str, *args: float) -> None:
        """다음 poll_events에서 지정한 창의 콜백이 호출되도록 예약합니다."""
        self.pending_events.append(lambda: self.windows[handle].callbacks[kind](handle, *args))

    def get_error(self) -> tuple[int, bytes | None]:
        error: tuple[int, bytes | None] = self._error
        self._error = (0, None)
        return error

    def init(self) -> int:
        return int(self._record("init"))

    def terminate(self) -> None:
        self._record("terminate")

    def poll_events(self) -> None:
        self._record("poll_events")
        events: list[Callable[[], None]] = self.pending_events
        self.pending_events = []
        for event in events:
            event()

    def default_window_hints(self) -> None:
        self.hints.clear()

    def window_hint(self, hint: int, value: int) -> None:
        self.hints[hint] = value

    def create_window(self, width: int, height: int, title: str, monitor: object, share: object) -> object | None:
        if not self._record("create_window", title, width, height):
            return None

        attributes: dict[int, int] = {
            hint: self.hints[hint] for hint in (self.RESIZABLE, self.DECORATED, self.FLOATING) if hint in self.hints
        }
        return self.add_window(title=title, size=(width, height), attributes=attributes)

    def destroy_window(self, window: object) -> None:
        self._record("destroy_window")
        if self.destroy_window_error is not None:
            raise self.destroy_window_error

        self.windows.pop(window, None)

    def get_window_title(self, window: object) -> str | None:
        self._record("get_window_title")
        return self.windows[window].title

    def set_window_title(self, window: object, title: str) -> None:
        if self._record("set_window_title", title):
            self.windows[window].title = title

    def get_window_pos(self, window: object) -> tuple[int, int]:
        return self.windows[window].position if self._record("get_window_pos") else (0, 0)

    def set_window_pos(self, window: object, x: int, y: int) -> None:
        if self._record("set_window_pos", x, y):
            self.windows[window].position = (x, y)

    def get_window_size(self, window: object) -> tuple[int, int]:
        return self.windows[window].size if self._record("get_window_size") else (0, 0)

    def set_window_size(self, window: object, width: int, height: int) -> None:
        if self._record("set_window_size", width, height):
            self.windows[window].size = (width, height)

    def get_framebuffer_size(self, window: object) -> tuple[int, int]:
        return self.windows[window].size if self._record("get_framebuffer_size") else (0, 0)

    def get_window_frame_size(self, window: object) -> tuple[int, int, int, int]:
        return self.windows[window].frame if self._record("get_window_frame_size") else (0, 0, 0, 0)

    def get_window_attrib(self, window: object, attrib: int) -> int:
        return self.windows[window].attributes[attrib] if self._record("get_window_attrib") else 0

    def set_window_attrib(self, window: object, attrib: int, value: int) -> None:
        if self._record("set_window_attrib", attrib, value):
            self.windows[window].attributes[attrib] = value

    def show_window(self, window: object) -> None:
        self._record("show_window")

    def iconify_window(self, window: object) -> None:
        self._record("iconify_window")

    def maximize_window(self, window: object) -> None:
        self._record("maximize_window")

    def get_primary_monitor(self) -> object | None:
        return self.monitor

    def get_video_mode(self, monitor: object) -> SimpleNamespace:
        return SimpleNamespace(size=SimpleNamespace(width=1920, height=1080), refresh_rate=60)

    def set_window_monitor(
        self, window: object, monitor: object, x: int, y: int, width: int, height: int, refresh_rate: int
    ) -> None:
        self._record("set_window_monitor", x, y, width, height, refresh_rate)

    def set_window_close_callback(self, window: object, callback: Callable[..., None]) -> None:
        self.windows[window].callbacks["close"] = callback

    def set_window_focus_callback(self, window: object, callback: Callable[..., None]) -> None:
        self.windows[window].callbacks["focus"] = callback

    def set_window_pos_callback(self, window: object, callback: Callable[..., None]) -> None:
        self.windows[window].callbacks["pos"] = callback

    def set_window_size_callback(self, window: object, callback: Callable[..., None]) -> None:
        self.windows[window].callbacks["size"] = callback

    def set_scroll_callback(self, window: object, callback: Callable[..., None]) -> None:
        self.windows[window].callbacks["scroll"] = callback

    def get_key(self, window: object, key: int) -> int:
        return int(key in self.windows[window].pressed_keys)

    def get_mouse_button(self, window: object, button: int) -> int:
        return int(button in self.windows[window].pressed_buttons)

    def get_cursor_pos(self, window: object) -> tuple[float, float]:
        return self.windows[window].cursor_position

    def set_input_mode(self, window: object, mode: int, value: int) -> None:
        if self._record("set_input_mode", mode, value):
            self.windows[window].cursor_mode = value

    def get_platform(self) -> int:
        return self.platform

    def get_win32_window(self, window: object) -> int:
        return 11

    def get_cocoa_window(self, window: object) -> int:
        return 22

    def get_wayland_display(self) -> int:
        return 33

    def get_wayland_window(self, window: object) -> int:
        return 34

    def get_x11_display(self) -> int:
        return 44

    def get_x11_window(self, window: object) -> int:
        return 45

    def _record(self, name: str, *args: object) -> bool:
        """호출을 기록하고, 실패로 지정된 함수면 GLFW 오류를 남긴 뒤 False를 반환합니다."""
        self.calls.append((name, *map(str, args)))
        if name not in self.failures:
            return True

        self._error = (glfw.PLATFORM_ERROR, b"mock glfw error")
        return False


@pytest.fixture
def mock_glfw(monkeypatch: pytest.MonkeyPatch) -> MockGLFW:
    """플랫폼 모듈의 GLFW 참조를 모의 구현으로 교체합니다."""
    mock: MockGLFW = MockGLFW()
    for module in (display_module, display_subsystem_module, event_subsystem_module, input_subsystem_module):
        monkeypatch.setattr(module, "glfw", mock)
    return mock


@pytest.fixture(scope="session", params=_GPU_BACKENDS.get(sys.platform, ("Vulkan",)))
def gpu_backend(request: pytest.FixtureRequest) -> str:
    """현재 환경에서 사용할 수 있는 wgpu 백엔드 이름을 차례로 제공합니다."""
    backend: str = request.param
    available: set[str] = {adapter.info["backend_type"] for adapter in wgpu.gpu.enumerate_adapters_sync()}
    if backend not in available:
        pytest.skip(f"{backend} 어댑터가 없는 환경입니다.")

    return backend


@pytest.fixture(scope="module")
def gpu_device(gpu_backend: str) -> Iterator[GPUDevice]:
    """모듈 안의 테스트가 공유하는 실제 GPU 장치를 제공합니다."""
    device: GPUDevice = RenderSubsystem()._create_device(GPUDeviceOptions(driver_name=gpu_backend))
    yield device
    device.wait_for_idle()
    device.release()


@pytest.fixture(scope="module")
def gpu(gpu_device: GPUDevice) -> GPUTester:
    """공유 GPU 장치를 사용하는 검증 도우미를 제공합니다."""
    return GPUTester(gpu_device)
