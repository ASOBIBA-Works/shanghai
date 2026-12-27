"""플랫폼 창과 연결된 SDL3 GPU 스왑 체인과 깊이 버퍼를 관리합니다."""

from __future__ import annotations

from ctypes import byref, c_uint32
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .._dependencies._sdl3_helpers import _check_sdl_result, _to_int
from .gpu_resource import GPUResource
from .gpu_target import GPUTarget
from .gpu_texture import GPUTexture, GPUTextureOptions, GPUTextureUsage
from .gpu_types import GPUTextureFormat

if TYPE_CHECKING:
    from ..platform import Display
    from .gpu_command_buffer import GPUCommandBuffer
    from .gpu_device import GPUDevice

_DEPTH_FORMAT_CANDIDATES: tuple[GPUTextureFormat, ...] = (
    GPUTextureFormat.D32_FLOAT,
    GPUTextureFormat.D24_UNORM,
    GPUTextureFormat.D16_UNORM,
)


class GPUSwapChain(GPUResource):
    """출력 창에 연결된 스왑 체인 타깃 획득과 깊이 텍스처 크기를 관리합니다."""

    def __init__(self, device: GPUDevice, display: Display) -> None:
        """이미 GPU 장치에 연결된 창으로 스왑 체인을 초기화합니다.

        Args:
            device: 창이 연결된 GPU 장치
            display: 렌더링 결과를 표시할 플랫폼 창

        Raises:
            RuntimeError: 컬러 형식을 확인하지 못했거나 지원 깊이 형식이 없는 경우
        """
        native_device: SDL.GPUDevice = device._native_handle
        native_window: SDL.Window = display._native_handle
        raw_format: int = _to_int(SDL.GetGPUSwapchainTextureFormat(native_device, native_window))
        color_format: GPUTextureFormat = GPUTextureFormat._from_sdl(raw_format)
        if color_format is GPUTextureFormat.INVALID:
            raise RuntimeError("스왑 체인의 컬러 픽셀 형식을 확인하지 못했습니다.")

        depth_format: GPUTextureFormat | None = None
        for candidate in _DEPTH_FORMAT_CANDIDATES:
            if device.supports_texture_format(candidate, GPUTextureUsage.DEPTH_STENCIL_TARGET):
                depth_format = candidate
                break

        if depth_format is None:
            raise RuntimeError("GPU 장치에서 사용 가능한 깊이 텍스처 형식을 찾지 못했습니다.")

        self._window: SDL.Window | None = native_window
        self._color_format: GPUTextureFormat = color_format
        self._depth_format: GPUTextureFormat = depth_format
        self._depth_texture: GPUTexture | None = None

    @property
    def color_format(self) -> GPUTextureFormat:
        """스왑 체인 컬러 텍스처의 픽셀 형식을 반환합니다."""
        return self._color_format

    @property
    def depth_format(self) -> GPUTextureFormat:
        """관리 중인 깊이 텍스처의 픽셀 형식을 반환합니다."""
        return self._depth_format

    @property
    @override
    def is_valid(self) -> bool:
        """창이 아직 GPU 장치에 연결되어 있는지 반환합니다."""
        return self._window is not None

    def acquire_color_target(self, command_buffer: GPUCommandBuffer) -> GPUTarget | None:
        """현재 프레임의 스왑 체인 컬러 타깃을 획득합니다.

        Args:
            command_buffer: 스왑 체인 획득을 기록할 명령 버퍼

        Returns:
            렌더 패스에 전달할 컬러 타깃, 창이 최소화되었거나 사용할 수 없으면 None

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
            command_buffer._native_handle, window, byref(color_texture), byref(width), byref(height)
        )
        _check_sdl_result(acquired, "스왑 체인 텍스처 획득")
        if not color_texture or width.value == 0 or height.value == 0:
            return None

        return GPUTarget(color_texture, self._color_format, (width.value, height.value))

    def acquire_depth_target(self, device: GPUDevice, size: tuple[int, int]) -> GPUTarget:
        """지정한 크기에 맞는 스왑 체인 깊이 타깃을 반환하며 필요 시 재생성합니다.

        Args:
            device: 깊이 텍스처 생성·관리에 사용할 GPU 장치
            size: 깊이 타깃의 (너비, 높이) 픽셀 크기

        Returns:
            지정한 크기의 깊이 타깃

        Raises:
            ValueError: 너비 또는 높이가 양수가 아닌 경우
            RuntimeError: 스왑 체인이 이미 해제되었거나 텍스처 생성에 실패한 경우
        """
        if self._window is None:
            raise RuntimeError("GPU 스왑 체인이 이미 해제되었습니다.")

        depth_texture: GPUTexture = self._ensure_depth_texture(device, size[0], size[1], self._depth_format)
        return GPUTarget.from_texture(depth_texture)

    @override
    def release(self, device: GPUDevice) -> None:
        """관리 중인 깊이 텍스처를 해제하고 창 연결을 끊습니다.

        Args:
            device: 해당 스왑 체인이 연결된 GPU 장치

        Raises:
            RuntimeError: GPU 장치가 이미 종료된 경우

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 창을 파괴하거나 장치를 닫기 전에 반드시 호출해야 합니다.
        """
        window: SDL.Window | None = self._window
        if window is None:
            return

        native_device: SDL.GPUDevice = device._native_handle
        try:
            if self._depth_texture is not None:
                self._depth_texture.release(device)
                self._depth_texture = None
        finally:
            SDL.ReleaseWindowFromGPUDevice(native_device, window)
            self._window = None

    def _ensure_depth_texture(
        self,
        device: GPUDevice,
        width: int,
        height: int,
        depth_format: GPUTextureFormat,
    ) -> GPUTexture:
        current: GPUTexture | None = self._depth_texture
        if current is not None and current.size == (width, height):
            return current

        new_depth: GPUTexture = device.create_gpu_texture(
            GPUTextureOptions(
                width=width,
                height=height,
                texture_format=depth_format,
                usage=GPUTextureUsage.DEPTH_STENCIL_TARGET,
            )
        )
        if current is not None:
            current.release(device)

        self._depth_texture = new_depth
        return new_depth
