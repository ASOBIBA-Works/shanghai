"""플랫폼 창과 연결된 SDL3 GPU 스왑 체인과 깊이 버퍼를 관리합니다."""

from __future__ import annotations

from ctypes import byref, c_uint32
from typing import TYPE_CHECKING

from .._dependencies import SDL
from ..platform.display import _check_sdl_result
from .gpu_target import GPUTarget
from .gpu_texture import GPUTexture2D, GPUTexture2DCreateInfo, GPUTextureUsage

if TYPE_CHECKING:
    from ..platform import Display
    from .gpu_command_buffer import GPUCommandBuffer
    from .gpu_device import GPUDevice
    from .gpu_types import GPUTextureFormat


class GPUSwapChain:
    """출력 창에 연결된 스왑 체인 타깃 획득과 깊이 텍스처 크기를 관리합니다."""

    def __init__(
        self,
        device: GPUDevice,
        display: Display,
        window: SDL.Window,
        color_format: GPUTextureFormat,
        *,
        depth_format: GPUTextureFormat | None = None,
    ) -> None:
        """이미 GPU 장치에 연결된 창과 형식 정보로 스왑 체인을 초기화합니다.

        Args:
            device: 창이 연결된 GPU 장치
            display: 렌더링 결과를 표시할 플랫폼 창
            window: GPU 장치에 연결된 네이티브 창 핸들
            color_format: 스왑 체인 컬러 텍스처의 픽셀 형식
            depth_format: 자동 관리할 깊이 텍스처의 픽셀 형식, 미사용 시 None
        """
        self._device: GPUDevice = device
        self._display: Display = display
        self._window: SDL.Window | None = window
        self._color_format: GPUTextureFormat = color_format
        self._depth_format: GPUTextureFormat | None = depth_format
        self._depth_texture: GPUTexture2D | None = None

    @property
    def display(self) -> Display:
        """스왑 체인이 연결된 플랫폼 창을 반환합니다."""
        return self._display

    @property
    def color_format(self) -> GPUTextureFormat:
        """스왑 체인 컬러 텍스처의 픽셀 형식을 반환합니다."""
        return self._color_format

    @property
    def depth_format(self) -> GPUTextureFormat | None:
        """관리 중인 깊이 텍스처의 픽셀 형식을 반환합니다."""
        return self._depth_format

    @property
    def is_valid(self) -> bool:
        """창이 아직 GPU 장치에 연결되어 있는지 반환합니다."""
        return self._window is not None

    def acquire_target(self, command_buffer: GPUCommandBuffer) -> GPUTarget | None:
        """현재 프레임의 스왑 체인 타깃을 획득합니다.

        Args:
            command_buffer: 스왑 체인 획득을 기록할 명령 버퍼

        Returns:
            렌더 패스에 전달할 타깃, 창이 최소화되었거나 사용할 수 없으면 None

        Raises:
            RuntimeError: 스왑 체인이 해제되었거나 획득 호출에 실패한 경우
        """
        window: SDL.Window | None = self._window
        if window is None:
            raise RuntimeError("GPU 스왑 체인이 이미 해제되었습니다.")

        color_texture: SDL.GPUTexture = SDL.GPUTexturePointer()
        width: c_uint32 = c_uint32()
        height: c_uint32 = c_uint32()
        acquired: bool = SDL.WaitAndAcquireGPUSwapchainTexture(
            command_buffer._require_open(), window, byref(color_texture), byref(width), byref(height)
        )
        _check_sdl_result(acquired, "스왑 체인 텍스처 획득")
        if not color_texture:
            return None

        target_width: int = width.value
        target_height: int = height.value
        depth_handle: SDL.GPUTexture | None = None
        if self._depth_format is not None:
            depth_texture: GPUTexture2D = self._ensure_depth_texture(target_width, target_height, self._depth_format)
            depth_handle = depth_texture._require_open()

        return GPUTarget(
            color_texture,
            target_width,
            target_height,
            self._color_format,
            depth_texture=depth_handle,
            depth_format=self._depth_format,
            is_swapchain=True,
        )

    def close(self) -> None:
        """관리 중인 깊이 텍스처를 해제하고 창 연결을 끊습니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 창을 파괴하거나 장치를 닫기 전에 반드시 호출해야 합니다.
        """
        window: SDL.Window | None = self._window
        if window is None:
            return

        try:
            if self._depth_texture is not None:
                self._depth_texture.close()
                self._depth_texture = None
        finally:
            SDL.ReleaseWindowFromGPUDevice(self._device._require_open(), window)
            self._window = None

    def _ensure_depth_texture(self, width: int, height: int, depth_format: GPUTextureFormat) -> GPUTexture2D:
        current: GPUTexture2D | None = self._depth_texture
        if current is not None and current.size == (width, height):
            return current

        new_depth: GPUTexture2D = self._device.create_texture_2d(
            GPUTexture2DCreateInfo(
                width=width,
                height=height,
                texture_format=depth_format,
                usage=GPUTextureUsage.DEPTH_STENCIL_TARGET,
            )
        )
        if current is not None:
            current.close()

        self._depth_texture = new_depth
        return new_depth
