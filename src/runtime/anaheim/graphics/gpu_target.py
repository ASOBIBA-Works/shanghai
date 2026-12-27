"""렌더 패스에 바인딩하는 단일 텍스처 타깃 뷰를 정의합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .._dependencies import SDL
    from .gpu_texture import GPUTexture
    from .gpu_types import GPUTextureFormat


class GPUTarget:
    """렌더 패스에 바인딩할 단일 텍스처의 핸들, 픽셀 형식 및 크기를 보관합니다.

    Note:
        해당 객체는 텍스처의 소유권을 가지지 않습니다.
        스왑 체인에서 획득한 타깃은 연결된 명령 버퍼가 제출·취소될 때까지만 유효합니다.
    """

    def __init__(self, handle: SDL.GPUTexture, texture_format: GPUTextureFormat, size: tuple[int, int]) -> None:
        """네이티브 텍스처 핸들, 픽셀 형식 및 크기로 타깃 뷰를 초기화합니다.

        Args:
            handle: SDL3 GPU 텍스처 네이티브 핸들
            texture_format: 타깃의 픽셀 형식
            size: 타깃의 (너비, 높이) 픽셀 크기
        """
        self._handle: SDL.GPUTexture = handle
        self._format: GPUTextureFormat = texture_format
        self._size: tuple[int, int] = size

    @classmethod
    def from_texture(cls, texture: GPUTexture) -> GPUTarget:
        """GPU 텍스처로부터 렌더 타깃 뷰를 만듭니다.

        Args:
            texture: 렌더 타깃으로 사용할 GPU 텍스처

        Returns:
            생성된 렌더 타깃 뷰

        Raises:
            RuntimeError: 전달한 텍스처가 이미 해제된 경우
        """
        return cls(texture._native_handle, texture.texture_format, texture.size)

    @property
    def width(self) -> int:
        """타깃의 픽셀 너비를 반환합니다."""
        return self._size[0]

    @property
    def height(self) -> int:
        """타깃의 픽셀 높이를 반환합니다."""
        return self._size[1]

    @property
    def size(self) -> tuple[int, int]:
        """타깃의 (너비, 높이) 픽셀 크기를 반환합니다."""
        return self._size

    @property
    def texture_format(self) -> GPUTextureFormat:
        """타깃의 픽셀 형식을 반환합니다."""
        return self._format

    @property
    def _native_handle(self) -> SDL.GPUTexture:
        return self._handle
