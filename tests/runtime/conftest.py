"""런타임 테스트에서 공유하는 모의 SDL3와 GPU 장치 픽스처를 제공합니다."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, cast

import pytest
import wgpu

from anaheim._dependencies import _sdl3_helpers as sdl3_helpers_module
from anaheim.graphics import GPUDevice, GPUDeviceOptions, RenderSubsystem
from anaheim.platform import display as display_module
from anaheim.platform import display_subsystem as display_subsystem_module

from .gpu_helpers import GPUTester

_GPU_BACKENDS: dict[str, tuple[str, ...]] = {"win32": ("Vulkan", "D3D12"), "darwin": ("Metal",)}
"""운영체제별로 검증할 wgpu 백엔드 이름이며, 목록에 없으면 Vulkan만 검증합니다."""


class MockCDataInt:
    """ctypes 정수 래퍼 계약을 흉내 내는 테스트용 객체."""

    def __init__(self, value: int) -> None:
        self.value: int = value


@dataclass(slots=True)
class MockWindowState:
    """모의 SDL 창 하나의 내부 상태를 보관합니다."""

    window_id: int | MockCDataInt
    """창 식별자."""

    title: bytes | None = b"anaheim"
    """현재 창 제목 바이트열."""

    position: tuple[int, int] = (10, 20)
    """현재 창 좌표."""

    size: tuple[int, int] = (1280, 720)
    """현재 클라이언트 영역 크기."""

    borders: tuple[int, int, int, int] = (30, 8, 8, 8)
    """상, 좌, 하, 우 장식 두께."""

    flags: int | MockCDataInt = 0
    """현재 창 비트 플래그."""


class MockSDL:
    """Display와 DisplaySubsystem 단위 테스트용 모의 SDL3 바인딩을 제공합니다."""

    INIT_VIDEO: int = 0x20
    WINDOW_HIDDEN: int = 0x08
    WINDOW_RESIZABLE: int = 0x20
    WINDOW_BORDERLESS: int = 0x10
    WINDOW_MINIMIZED: int = 0x40
    WINDOW_ALWAYS_ON_TOP: int = 0x10000

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.windows: dict[object, MockWindowState] = {}
        self.results: dict[str, bool] = {}
        self.error_message: bytes | None = b"mock sdl error"
        self.create_window_handles: list[object | None] = []
        self.window_id_override: int | MockCDataInt | None = None
        self.destroy_window_error: BaseException | None = None
        self._next_id: int = 1

    def add_window(
        self,
        *,
        window_id: int | MockCDataInt | None = None,
        title: bytes | None = b"anaheim",
        position: tuple[int, int] = (10, 20),
        size: tuple[int, int] = (1280, 720),
        borders: tuple[int, int, int, int] = (30, 8, 8, 8),
        flags: int | MockCDataInt = 0,
    ) -> object:
        """테스트용 모의 창 핸들을 등록하고 반환합니다."""
        handle: object = object()
        resolved_id: int | MockCDataInt = self._allocate_id() if window_id is None else window_id
        self.windows[handle] = MockWindowState(
            window_id=resolved_id,
            title=title,
            position=position,
            size=size,
            borders=borders,
            flags=flags,
        )
        return handle

    def InitSubSystem(self, flags: int) -> bool:
        self.calls.append(("InitSubSystem", str(flags)))
        return self.results.get("InitSubSystem", True)

    def QuitSubSystem(self, flags: int) -> None:
        self.calls.append(("QuitSubSystem", str(flags)))

    def GetError(self) -> bytes | None:
        self.calls.append(("GetError",))
        return self.error_message

    def CreateWindow(self, title: bytes, w: int, h: int, flags: int) -> object | None:
        self.calls.append(("CreateWindow", title.decode("utf-8", errors="replace"), str(w), str(h), str(flags)))
        if self.create_window_handles:
            return self.create_window_handles.pop(0)

        if not self.results.get("CreateWindow", True):
            return None

        resolved_id: int | MockCDataInt = (
            self._allocate_id() if self.window_id_override is None else self.window_id_override
        )
        return self.add_window(window_id=resolved_id, title=title, size=(w, h), flags=flags)

    def DestroyWindow(self, window: object) -> None:
        self.calls.append(("DestroyWindow", str(id(window))))
        if self.destroy_window_error is not None:
            raise self.destroy_window_error

        self.windows.pop(window, None)

    def GetWindowID(self, window: object) -> int | MockCDataInt:
        self.calls.append(("GetWindowID", str(id(window))))
        return self.windows[window].window_id

    def GetWindowTitle(self, window: object) -> bytes | None:
        self.calls.append(("GetWindowTitle", str(id(window))))
        return self.windows[window].title

    def SetWindowTitle(self, window: object, title: bytes) -> bool:
        self.calls.append(("SetWindowTitle", title.decode("utf-8", errors="replace")))
        if not self.results.get("SetWindowTitle", True):
            return False

        self.windows[window].title = title
        return True

    def GetWindowPosition(self, window: object, x: object, y: object) -> bool:
        self.calls.append(("GetWindowPosition", str(id(window))))
        if not self.results.get("GetWindowPosition", True):
            return False

        pos_x, pos_y = self.windows[window].position
        _set_c_int(x, pos_x)
        _set_c_int(y, pos_y)
        return True

    def SetWindowPosition(self, window: object, x: int, y: int) -> bool:
        self.calls.append(("SetWindowPosition", str(x), str(y)))
        if not self.results.get("SetWindowPosition", True):
            return False

        self.windows[window].position = (x, y)
        return True

    def GetWindowSize(self, window: object, w: object, h: object) -> bool:
        self.calls.append(("GetWindowSize", str(id(window))))
        if not self.results.get("GetWindowSize", True):
            return False

        width, height = self.windows[window].size
        _set_c_int(w, width)
        _set_c_int(h, height)
        return True

    def GetWindowSizeInPixels(self, window: object, w: object, h: object) -> bool:
        self.calls.append(("GetWindowSizeInPixels", str(id(window))))
        if not self.results.get("GetWindowSizeInPixels", True):
            return False

        width, height = self.windows[window].size
        _set_c_int(w, width)
        _set_c_int(h, height)
        return True

    def SetWindowSize(self, window: object, w: int, h: int) -> bool:
        self.calls.append(("SetWindowSize", str(w), str(h)))
        if not self.results.get("SetWindowSize", True):
            return False

        self.windows[window].size = (w, h)
        return True

    def GetWindowBordersSize(
        self,
        window: object,
        top: object,
        left: object,
        bottom: object,
        right: object,
    ) -> bool:
        self.calls.append(("GetWindowBordersSize", str(id(window))))
        if not self.results.get("GetWindowBordersSize", True):
            return False

        b_top, b_left, b_bottom, b_right = self.windows[window].borders
        _set_c_int(top, b_top)
        _set_c_int(left, b_left)
        _set_c_int(bottom, b_bottom)
        _set_c_int(right, b_right)
        return True

    def GetWindowFlags(self, window: object) -> int | MockCDataInt:
        self.calls.append(("GetWindowFlags", str(id(window))))
        return self.windows[window].flags

    def SetWindowBordered(self, window: object, bordered: bool) -> bool:
        self.calls.append(("SetWindowBordered", str(bordered)))
        if not self.results.get("SetWindowBordered", True):
            return False

        current_flags: int = _raw_int(self.windows[window].flags)
        if bordered:
            self.windows[window].flags = current_flags & ~self.WINDOW_BORDERLESS
        else:
            self.windows[window].flags = current_flags | self.WINDOW_BORDERLESS
        return True

    def SetWindowResizable(self, window: object, resizable: bool) -> bool:
        self.calls.append(("SetWindowResizable", str(resizable)))
        if not self.results.get("SetWindowResizable", True):
            return False

        current_flags: int = _raw_int(self.windows[window].flags)
        if resizable:
            self.windows[window].flags = current_flags | self.WINDOW_RESIZABLE
        else:
            self.windows[window].flags = current_flags & ~self.WINDOW_RESIZABLE
        return True

    def SetWindowAlwaysOnTop(self, window: object, on_top: bool) -> bool:
        self.calls.append(("SetWindowAlwaysOnTop", str(on_top)))
        if not self.results.get("SetWindowAlwaysOnTop", True):
            return False

        current_flags: int = _raw_int(self.windows[window].flags)
        if on_top:
            self.windows[window].flags = current_flags | self.WINDOW_ALWAYS_ON_TOP
        else:
            self.windows[window].flags = current_flags & ~self.WINDOW_ALWAYS_ON_TOP
        return True

    def ShowWindow(self, window: object) -> bool:
        self.calls.append(("ShowWindow", str(id(window))))
        return self.results.get("ShowWindow", True)

    def MinimizeWindow(self, window: object) -> bool:
        self.calls.append(("MinimizeWindow", str(id(window))))
        return self.results.get("MinimizeWindow", True)

    def MaximizeWindow(self, window: object) -> bool:
        self.calls.append(("MaximizeWindow", str(id(window))))
        return self.results.get("MaximizeWindow", True)

    def SetWindowFullscreen(self, window: object, fullscreen: bool) -> bool:
        self.calls.append(("SetWindowFullscreen", str(fullscreen)))
        return self.results.get("SetWindowFullscreen", True)

    def _allocate_id(self) -> int:
        allocated: int = self._next_id
        self._next_id += 1
        return allocated


def _set_c_int(target: object, value: int) -> None:
    """ctypes.byref(c_int) 인자가 감싼 정수 객체에 값을 기록합니다."""
    # _CArgObject._obj는 비공개 속성이라 타입 계약 밖 경계에서만 Any를 사용합니다.
    cast(Any, target)._obj.value = value


def _raw_int(value: int | MockCDataInt) -> int:
    """정수 또는 모의 CDataInt에서 파이썬 정수를 추출합니다."""
    if isinstance(value, int):
        return value

    return value.value


@pytest.fixture
def mock_sdl(monkeypatch: pytest.MonkeyPatch) -> MockSDL:
    """Display와 DisplaySubsystem의 SDL 참조를 모의 구현으로 교체합니다."""
    sdl: MockSDL = MockSDL()
    monkeypatch.setattr(display_module, "SDL", sdl)
    monkeypatch.setattr(display_subsystem_module, "SDL", sdl)
    monkeypatch.setattr(sdl3_helpers_module, "SDL", sdl)
    return sdl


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
