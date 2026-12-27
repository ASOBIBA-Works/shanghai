"""렌더 패스에 바인딩하는 컬러·깊이 타깃 뷰를 정의합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .._dependencies import SDL
    from .gpu_texture import GPUTexture2D
    from .gpu_types import GPUTextureFormat


class GPUTarget:
    """렌더 패스가 출력할 컬러 텍스처와 선택적 깊이 텍스처를 묶습니다.

    Note:
        해당 객체는 텍스처의 소유권을 가지지 않으며, 스왑 체인 타깃은
        연결된 명령 버퍼가 제출되거나 취소될 때까지만 유효합니다.
    """

    def __init__(
        self,
        color_texture: SDL.GPUTexture,
        width: int,
        height: int,
        color_format: GPUTextureFormat,
        *,
        depth_texture: SDL.GPUTexture | None = None,
        depth_format: GPUTextureFormat | None = None,
        is_swapchain: bool = False,
    ) -> None:
        """컬러·깊이 네이티브 텍스처 핸들로 렌더 타깃 뷰를 초기화합니다.

        Args:
            color_texture: 컬러 출력용 네이티브 텍스처 핸들
            width: 타깃의 픽셀 너비
            height: 타깃의 픽셀 높이
            color_format: 컬러 타깃의 픽셀 형식
            depth_texture: 함께 사용할 깊이·스텐실 네이티브 텍스처 핸들
            depth_format: 깊이·스텐실 타깃의 픽셀 형식
            is_swapchain: 스왑 체인에서 빌려 온 비소유 타깃인지 여부
        """
        self._color_texture: SDL.GPUTexture = color_texture
        self._width: int = width
        self._height: int = height
        self._color_format: GPUTextureFormat = color_format
        self._depth_texture: SDL.GPUTexture | None = depth_texture
        self._depth_format: GPUTextureFormat | None = depth_format
        self._is_swapchain: bool = is_swapchain

    @classmethod
    def from_texture(cls, color: GPUTexture2D, *, depth: GPUTexture2D | None = None) -> GPUTarget:
        """오프스크린 2차원 텍스처로부터 렌더 타깃 뷰를 만듭니다.

        Args:
            color: 컬러 출력으로 사용할 2차원 텍스처
            depth: 함께 사용할 깊이·스텐실 텍스처

        Returns:
            생성된 렌더 타깃 뷰

        Raises:
            ValueError: 컬러와 깊이 텍스처의 픽셀 크기가 서로 다른 경우
        """
        if depth is not None and color.size != depth.size:
            raise ValueError("컬러 타깃과 깊이 타깃의 픽셀 크기가 일치해야 합니다.")

        return cls(
            color._require_open(),
            color.width,
            color.height,
            color.texture_format,
            depth_texture=depth._require_open() if depth is not None else None,
            depth_format=depth.texture_format if depth is not None else None,
            is_swapchain=False,
        )

    @property
    def width(self) -> int:
        """타깃의 픽셀 너비를 반환합니다."""
        return self._width

    @property
    def height(self) -> int:
        """타깃의 픽셀 높이를 반환합니다."""
        return self._height

    @property
    def size(self) -> tuple[int, int]:
        """타깃의 (너비, 높이) 픽셀 크기를 반환합니다."""
        return self._width, self._height

    @property
    def color_format(self) -> GPUTextureFormat:
        """컬러 타깃의 픽셀 형식을 반환합니다."""
        return self._color_format

    @property
    def depth_format(self) -> GPUTextureFormat | None:
        """연결된 깊이 타깃의 픽셀 형식을 반환합니다."""
        return self._depth_format

    @property
    def is_swapchain(self) -> bool:
        """스왑 체인에서 빌려 온 타깃인지 반환합니다."""
        return self._is_swapchain

    @property
    def _native_color(self) -> SDL.GPUTexture:
        return self._color_texture

    @property
    def _native_depth(self) -> SDL.GPUTexture | None:
        return self._depth_texture
