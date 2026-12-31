"""활성 GPU 복사 패스의 버퍼·텍스처 전송 및 복사 기능을 제공합니다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, override

import wgpu

from .gpu_pass_base import GPUPassBase
from .gpu_resource import _COPY_ALIGNMENT, _align_copy_size
from .gpu_texture import GPUTextureType
from .gpu_transfer_buffer import GPUTransferBufferUsage

if TYPE_CHECKING:
    from .gpu_buffer import GPUBuffer
    from .gpu_texture import GPUTexture
    from .gpu_transfer_buffer import GPUTransferBuffer


@dataclass(frozen=True, slots=True)
class GPUTransferBufferLocation:
    """버퍼 업로드·다운로드 시 전송 버퍼 측 위치를 정의합니다."""

    transfer_buffer: GPUTransferBuffer
    """데이터를 읽거나 기록할 전송 버퍼."""

    offset: int = 0
    """전송 버퍼 시작 기준 바이트 오프셋."""


@dataclass(frozen=True, slots=True)
class GPUBufferLocation:
    """버퍼 복사·전송의 GPU 버퍼 측 위치를 정의합니다."""

    buffer: GPUBuffer
    """대상 GPU 버퍼."""

    offset: int = 0
    """버퍼 시작 기준 바이트 오프셋."""


@dataclass(frozen=True, slots=True)
class GPUTextureTransferInfo:
    """텍스처 업로드·다운로드 시 전송 버퍼 측 데이터 레이아웃을 정의합니다."""

    transfer_buffer: GPUTransferBuffer
    """데이터를 읽거나 기록할 전송 버퍼."""

    offset: int = 0
    """전송 버퍼 시작 기준 바이트 오프셋."""

    pixels_per_row: int = 0
    """행 간격 픽셀 수(0이면 복사 너비 사용)."""

    rows_per_layer: int = 0
    """레이어당 행 수(0이면 복사 높이 사용)."""


@dataclass(frozen=True, slots=True)
class GPUTextureLocation:
    """텍스처 복사·전송의 시작 위치와 서브리소스를 정의합니다."""

    texture: GPUTexture
    """대상 GPU 텍스처."""

    x: int = 0
    """시작 X 픽셀 좌표."""

    y: int = 0
    """시작 Y 픽셀 좌표."""

    z: int = 0
    """시작 Z 픽셀 좌표."""

    mip_level: int = 0
    """대상 밉맵 레벨."""

    layer: int = 0
    """대상 텍스처 배열 레이어."""


class GPUCopyPass(GPUPassBase[wgpu.GPUCommandEncoder]):
    """전송 버퍼와 GPU 버퍼·텍스처 간의 업로드, 다운로드, 복사 명령을 기록합니다."""

    _TEXTURE_ROW_ALIGNMENT: ClassVar[int] = 256
    """여러 행을 한 번에 복사할 때 wgpu가 행 간격에 요구하는 바이트 정렬."""

    def __init__(self, handle: wgpu.GPUCommandEncoder) -> None:
        """복사 명령을 기록할 명령 인코더로 초기화합니다.

        Args:
            handle: 소속 명령 버퍼의 wgpu 명령 인코더
        """
        super().__init__(handle)

    def upload_buffer(
        self,
        source: GPUTransferBufferLocation,
        destination: GPUBufferLocation,
        size: int,
    ) -> None:
        """전송 버퍼 데이터를 GPU 버퍼로 업로드합니다.

        Args:
            source: 데이터를 읽을 업로드용 전송 버퍼 위치
            destination: 데이터를 받을 GPU 버퍼 위치
            size: 업로드할 바이트 수

        Raises:
            ValueError: 용도가 UPLOAD가 아니거나 오프셋·크기의 범위 또는 정렬이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            오프셋은 4의 배수여야 하며, 대상 버퍼의 끝까지 쓰는 경우가 아니면 크기도 4의 배수여야 합니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if source.transfer_buffer.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼만 버퍼 업로드에 사용할 수 있습니다.")

        source.transfer_buffer._validate_range(source.offset, size)
        destination.buffer._validate_copy_range(destination.offset, size)
        self._copy_native_buffer(
            handle,
            source.transfer_buffer._native_buffer,
            source.offset,
            destination.buffer._native_buffer,
            destination.offset,
            size,
        )

    def download_buffer(
        self,
        source: GPUBufferLocation,
        destination: GPUTransferBufferLocation,
        size: int,
    ) -> None:
        """GPU 버퍼 데이터를 다운로드용 전송 버퍼로 복사합니다.

        Args:
            source: 데이터를 읽을 GPU 버퍼 위치
            destination: 데이터를 받을 다운로드용 전송 버퍼 위치
            size: 다운로드할 바이트 수

        Raises:
            ValueError: 용도가 DOWNLOAD가 아니거나 오프셋·크기의 범위 또는 정렬이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            오프셋은 4의 배수여야 하며, 대상 버퍼의 끝까지 쓰는 경우가 아니면 크기도 4의 배수여야 합니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if destination.transfer_buffer.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼만 버퍼 다운로드에 사용할 수 있습니다.")

        source.buffer._validate_range(source.offset, size)
        destination.transfer_buffer._validate_copy_range(destination.offset, size)
        self._copy_native_buffer(
            handle,
            source.buffer._native_buffer,
            source.offset,
            destination.transfer_buffer._native_buffer,
            destination.offset,
            size,
        )

    def copy_buffer(
        self,
        source: GPUBufferLocation,
        destination: GPUBufferLocation,
        size: int,
    ) -> None:
        """GPU 버퍼의 지정 바이트 범위를 다른 GPU 버퍼로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 GPU 버퍼 위치
            destination: 데이터를 받을 대상 GPU 버퍼 위치
            size: 복사할 바이트 수

        Raises:
            ValueError: 원본과 대상이 같은 버퍼이거나 오프셋·크기의 범위 또는 정렬이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            오프셋은 4의 배수여야 하며, 대상 버퍼의 끝까지 쓰는 경우가 아니면 크기도 4의 배수여야 합니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if source.buffer is destination.buffer:
            raise ValueError("같은 GPU 버퍼 안에서는 복사할 수 없습니다.")

        source.buffer._validate_range(source.offset, size)
        destination.buffer._validate_copy_range(destination.offset, size)
        self._copy_native_buffer(
            handle,
            source.buffer._native_buffer,
            source.offset,
            destination.buffer._native_buffer,
            destination.offset,
            size,
        )

    def upload_texture(
        self,
        source: GPUTextureTransferInfo,
        destination: GPUTextureLocation,
        size: tuple[int, int, int],
    ) -> None:
        """전송 버퍼의 픽셀 데이터를 GPU 텍스처 영역으로 업로드합니다.

        Args:
            source: 픽셀 데이터를 보관한 업로드용 전송 정보
            destination: 데이터를 기록할 텍스처 시작 위치
            size: 업로드할 영역의 (너비, 높이, 깊이) 픽셀 크기

        Raises:
            ValueError: 전송 버퍼 용도·오프셋 또는 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            행 간격이 256바이트의 배수가 아니면 행마다 나누어 복사하므로 큰 텍스처에서는 배수로 맞추는 편이 빠릅니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if source.transfer_buffer.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼만 텍스처 업로드에 사용할 수 있습니다.")

        self._validate_texture_region(destination, size)
        for layout, origin, extent in self._split_texture_copy(source, destination, size):
            handle.copy_buffer_to_texture(
                layout,
                wgpu.TexelCopyTextureInfo(
                    texture=destination.texture._native_texture, mip_level=destination.mip_level, origin=origin
                ),
                extent,
            )

    def download_texture(
        self,
        source: GPUTextureLocation,
        destination: GPUTextureTransferInfo,
        size: tuple[int, int, int],
    ) -> None:
        """GPU 텍스처 영역을 다운로드용 전송 버퍼로 복사합니다.

        Args:
            source: 픽셀 데이터를 읽을 텍스처 시작 위치
            destination: 데이터를 받을 다운로드용 전송 정보
            size: 다운로드할 영역의 (너비, 높이, 깊이) 픽셀 크기

        Raises:
            ValueError: 전송 버퍼 용도·오프셋 또는 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우

        Note:
            행 간격이 256바이트의 배수가 아니면 행마다 나누어 복사하므로 큰 텍스처에서는 배수로 맞추는 편이 빠릅니다.
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        if destination.transfer_buffer.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼만 텍스처 다운로드에 사용할 수 있습니다.")

        self._validate_texture_region(source, size)
        for layout, origin, extent in self._split_texture_copy(destination, source, size):
            handle.copy_texture_to_buffer(
                wgpu.TexelCopyTextureInfo(
                    texture=source.texture._native_texture, mip_level=source.mip_level, origin=origin
                ),
                layout,
                extent,
            )

    def copy_texture(
        self,
        source: GPUTextureLocation,
        destination: GPUTextureLocation,
        size: tuple[int, int, int],
    ) -> None:
        """원본 텍스처 영역을 대상 텍스처의 지정 위치로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 텍스처 시작 위치
            destination: 데이터를 기록할 대상 텍스처 시작 위치
            size: 복사할 영역의 (너비, 높이, 깊이) 픽셀 크기

        Raises:
            ValueError: 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: wgpu.GPUCommandEncoder = self._native_handle
        self._validate_texture_region(source, size)
        self._validate_texture_region(destination, size)
        native_source, native_destination = (
            wgpu.TexelCopyTextureInfo(
                texture=location.texture._native_texture,
                mip_level=location.mip_level,
                origin=self._get_texture_origin(location),
            )
            for location in (source, destination)
        )
        handle.copy_texture_to_texture(native_source, native_destination, size)

    @override
    def _end(self) -> None:
        # wgpu의 복사 명령은 별도 패스 없이 인코더에 바로 기록되므로 참조만 비웁니다.
        self._handle = None

    @staticmethod
    def _copy_native_buffer(
        encoder: wgpu.GPUCommandEncoder,
        source: wgpu.GPUBuffer,
        source_offset: int,
        destination: wgpu.GPUBuffer,
        destination_offset: int,
        size: int,
    ) -> None:
        if source_offset % 4 != 0:
            raise ValueError("원본 버퍼 오프셋은 4의 배수여야 합니다.")

        try:
            encoder.copy_buffer_to_buffer(
                source, source_offset, destination, destination_offset, _align_copy_size(size)
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 버퍼 복사 기록에 실패했습니다. {error}") from error

    @staticmethod
    def _get_texture_origin(location: GPUTextureLocation) -> tuple[int, int, int]:
        # wgpu는 배열 레이어와 3차원 깊이를 모두 원점의 세 번째 좌표로 지정합니다.
        is_volume: bool = location.texture.texture_type is GPUTextureType.TEXTURE_3D
        return location.x, location.y, location.z if is_volume else location.layer

    @classmethod
    def _split_texture_copy(
        cls,
        info: GPUTextureTransferInfo,
        location: GPUTextureLocation,
        size: tuple[int, int, int],
    ) -> list[tuple[wgpu.TexelCopyBufferInfo, tuple[int, int, int], tuple[int, int, int]]]:
        width, height, depth = size
        pixel_size: int = location.texture.texture_format._transfer_pixel_size
        pixels_per_row: int = info.pixels_per_row or width
        rows_per_layer: int = info.rows_per_layer or height
        if pixels_per_row < width or rows_per_layer < height:
            raise ValueError("전송 버퍼의 행 간격과 레이어 행 수는 복사할 영역보다 작을 수 없습니다.")

        if info.offset < 0 or info.offset % _COPY_ALIGNMENT != 0:
            raise ValueError(f"전송 버퍼 오프셋은 0 이상인 {_COPY_ALIGNMENT}의 배수여야 합니다.")

        row_pitch: int = pixels_per_row * pixel_size
        layer_pitch: int = row_pitch * rows_per_layer
        used_size: int = layer_pitch * (depth - 1) + row_pitch * (height - 1) + width * pixel_size
        info.transfer_buffer._validate_range(info.offset, used_size)
        buffer: wgpu.GPUBuffer = info.transfer_buffer._native_buffer
        x, y, z = cls._get_texture_origin(location)
        if row_pitch % cls._TEXTURE_ROW_ALIGNMENT == 0:
            layout: wgpu.TexelCopyBufferInfo = wgpu.TexelCopyBufferInfo(
                buffer=buffer, offset=info.offset, bytes_per_row=row_pitch, rows_per_image=rows_per_layer
            )
            return [(layout, (x, y, z), size)]

        if row_pitch % _COPY_ALIGNMENT != 0 and (height > 1 or depth > 1):
            raise ValueError(f"전송 버퍼의 행 간격은 {_COPY_ALIGNMENT}바이트의 배수여야 합니다.")

        # 한 행만 복사하면 행 간격은 쓰이지 않으므로, 한 행씩 나누고 정렬 조건을 만족하는 값을 전달합니다.
        aligned_pitch: int = -(-row_pitch // cls._TEXTURE_ROW_ALIGNMENT) * cls._TEXTURE_ROW_ALIGNMENT
        return [
            (
                wgpu.TexelCopyBufferInfo(
                    buffer=buffer,
                    offset=info.offset + layer_pitch * layer + row_pitch * row,
                    bytes_per_row=aligned_pitch,
                    rows_per_image=1,
                ),
                (x, y + row, z + layer),
                (width, 1, 1),
            )
            for layer in range(depth)
            for row in range(height)
        ]

    @staticmethod
    def _validate_texture_region(location: GPUTextureLocation, size: tuple[int, int, int]) -> None:
        width, height, depth = size
        if width <= 0 or height <= 0 or depth <= 0:
            raise ValueError("텍스처 복사 너비·높이·깊이는 양수여야 합니다.")

        if location.x < 0 or location.y < 0 or location.z < 0 or location.mip_level < 0 or location.layer < 0:
            raise ValueError("텍스처 좌표·밉맵 레벨·레이어는 0 이상이어야 합니다.")

        texture: GPUTexture = location.texture
        if location.mip_level >= texture.num_levels:
            raise ValueError("텍스처 밉맵 레벨이 유효 범위를 벗어났습니다.")

        mip_width: int = max(1, texture.width >> location.mip_level)
        mip_height: int = max(1, texture.height >> location.mip_level)
        if location.x + width > mip_width or location.y + height > mip_height:
            raise ValueError("텍스처 복사 영역이 해당 밉맵 레벨의 크기를 벗어났습니다.")

        if texture.texture_type is GPUTextureType.TEXTURE_3D:
            if location.layer != 0:
                raise ValueError("3차원 텍스처의 레이어 인덱스는 0이어야 합니다.")

            mip_depth: int = max(1, texture.depth >> location.mip_level)
            if location.z + depth > mip_depth:
                raise ValueError("3차원 텍스처 복사 깊이가 해당 밉맵 레벨의 깊이를 벗어났습니다.")
            return

        if location.z != 0 or depth != 1:
            raise ValueError("2차원·큐브맵 계열 텍스처의 Z 좌표는 0, 깊이는 1이어야 합니다.")

        if location.layer >= texture.layer_count:
            raise ValueError("텍스처 레이어가 유효 범위를 벗어났습니다.")
