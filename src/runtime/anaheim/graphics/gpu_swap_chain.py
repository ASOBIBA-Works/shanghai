"""플랫폼 창에 렌더링 결과를 표시하는 GPU 스왑 체인과 깊이 버퍼를 관리합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import wgpu

from .gpu_resource import GPUResource
from .gpu_target import GPUTarget
from .gpu_texture import GPUTexture, GPUTextureFormat, GPUTextureOptions, GPUTextureUsage

if TYPE_CHECKING:
    from ..platform import Display
    from .gpu_device import GPUDevice


class GPUSwapChain(GPUResource):
    """출력 창의 컬러 타깃 획득과 화면 표시, 깊이 텍스처 크기를 관리합니다."""

    def __init__(self, device: GPUDevice, display: Display) -> None:
        """지정한 창에 출력할 스왑 체인을 구성합니다.

        Args:
            device: 렌더링에 사용할 GPU 장치
            display: 렌더링 결과를 표시할 플랫폼 창

        Raises:
            RuntimeError: 창 연결 또는 출력 형식 설정에 실패했거나 장치가 종료된 경우
        """
        native_device: wgpu.GPUDevice = device._native_device
        try:
            context: wgpu.GPUCanvasContext = wgpu.gpu.get_canvas_context(display._get_surface_info())
            # 셰이더 출력값이 자동으로 sRGB 변환되지 않도록 선호 형식의 선형 변형을 사용합니다.
            native_format: str = context.get_preferred_format(native_device.adapter).removesuffix("-srgb")
            color_format: GPUTextureFormat = GPUTextureFormat._from_wgpu(native_format)
            context.set_physical_size(*display.pixel_size)
            context.configure(device=native_device, format=native_format)
        except (wgpu.GPUError, ValueError) as error:
            raise RuntimeError(f"GPU 스왑 체인 구성에 실패했습니다. {error}") from error

        self._display: Display = display
        self._context: wgpu.GPUCanvasContext | None = context
        self._color_format: GPUTextureFormat = color_format
        self._depth_format: GPUTextureFormat = GPUTextureFormat.D32_FLOAT
        self._depth_texture: GPUTexture | None = None
        self._clear_color: tuple[int, int, int, int] = (0, 0, 0, 255)

    @property
    def display(self) -> Display:
        """렌더링 결과를 표시하는 창을 반환합니다."""
        return self._display

    @property
    def clear_color(self) -> tuple[int, int, int, int]:
        """해당 창의 렌더 패스를 시작할 때 화면을 채울 0~255 범위의 RGBA 색상을 반환합니다."""
        return self._clear_color

    @clear_color.setter
    def clear_color(self, value: tuple[int, int, int, int]) -> None:
        self._clear_color = value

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
        """스왑 체인이 아직 해제되지 않았는지 반환합니다."""
        return self._context is not None

    def acquire_color_target(self) -> GPUTarget | None:
        """현재 프레임의 스왑 체인 컬러 타깃을 획득합니다.

        Returns:
            렌더 패스에 전달할 컬러 타깃, 창이 최소화되었거나 이번 프레임을 건너뛰어야 하면 None

        Raises:
            RuntimeError: 스왑 체인이 해제되었거나 획득에 실패한 경우

        Note:
            획득한 타깃에 그린 명령을 제출한 뒤 present()를 호출해야 화면에 표시됩니다.
            표시하지 않은 타깃은 다음 호출에서 다시 반환되므로, 이전 내용을 지우고 그려야 합니다.
        """
        context: wgpu.GPUCanvasContext = self._native_context
        width, height = self._display.pixel_size
        if self._display.minimized or width <= 0 or height <= 0:
            return None

        context.set_physical_size(width, height)
        try:
            texture: wgpu.GPUTexture = context.get_current_texture()
            view: wgpu.GPUTextureView = texture.create_view()
        except wgpu.DrawCancelled:
            # 창이 가려졌거나 크기 변경 중이어서 이번 프레임에 쓸 텍스처가 없는 정상 상황입니다.
            return None
        except wgpu.GPUError as error:
            raise RuntimeError(f"스왑 체인 텍스처 획득에 실패했습니다. {error}") from error

        return GPUTarget(view, self._color_format, (texture.width, texture.height))

    def present(self) -> None:
        """획득한 컬러 타깃의 렌더링 결과를 창에 표시합니다.

        Raises:
            RuntimeError: 스왑 체인이 해제되었거나 표시에 실패한 경우

        Note:
            해당 타깃에 그린 명령 버퍼를 제출한 뒤 호출해야 하며, 획득한 타깃이 없으면 아무 작업도 수행하지 않습니다.
        """
        context: wgpu.GPUCanvasContext = self._native_context
        try:
            context.present()
        except wgpu.GPUError as error:
            raise RuntimeError(f"스왑 체인 화면 표시에 실패했습니다. {error}") from error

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
        if self._context is None:
            raise RuntimeError("GPU 스왑 체인이 이미 해제되었습니다.")

        depth_texture: GPUTexture = self._ensure_depth_texture(device, size[0], size[1], self._depth_format)
        return GPUTarget.from_texture(depth_texture)

    @override
    def release(self, device: GPUDevice) -> None:
        """관리 중인 깊이 텍스처를 해제하고 창 연결을 끊습니다.

        Args:
            device: 해당 스왑 체인을 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 창을 파괴하거나 장치를 닫기 전에 반드시 호출해야 합니다.
        """
        context: wgpu.GPUCanvasContext | None = self._context
        if context is None:
            return

        try:
            if self._depth_texture is not None:
                self._depth_texture.release(device)
                self._depth_texture = None
        finally:
            # 마지막 참조가 사라질 때 네이티브 surface가 해제되므로 구성을 해제한 뒤 참조를 비웁니다.
            self._context = None
            context.unconfigure()

    @property
    def _native_context(self) -> wgpu.GPUCanvasContext:
        if self._context is None:
            raise RuntimeError("GPU 스왑 체인이 이미 해제되었습니다.")

        return self._context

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
