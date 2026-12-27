"""활성 SDL3 GPU 복사 패스의 버퍼·텍스처 전송 및 복사 기능을 제공합니다."""

from __future__ import annotations

from ctypes import byref
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_pass_base import GPUPassBase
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


class GPUCopyPass(GPUPassBase[SDL.GPUCopyPass]):
    """전송 버퍼와 GPU 버퍼·텍스처 간의 업로드, 다운로드, 복사 명령을 기록합니다."""

    def __init__(self, handle: SDL.GPUCopyPass) -> None:
        """활성 네이티브 복사 패스 핸들을 감싸 초기화합니다.

        Args:
            handle: SDL3 GPU 복사 패스 네이티브 핸들
        """
        super().__init__(handle)

    def upload_buffer(
        self,
        source: GPUTransferBufferLocation,
        destination: GPUBufferLocation,
        size: int,
        *,
        cycle: bool = False,
    ) -> None:
        """전송 버퍼 데이터를 GPU 버퍼로 업로드합니다.

        Args:
            source: 데이터를 읽을 업로드용 전송 버퍼 위치
            destination: 데이터를 받을 GPU 버퍼 위치
            size: 업로드할 바이트 수
            cycle: 대상 버퍼가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 용도가 UPLOAD가 아니거나 오프셋·크기가 범위를 벗어난 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._native_handle
        if source.transfer_buffer.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼만 버퍼 업로드에 사용할 수 있습니다.")

        source.transfer_buffer._validate_range(source.offset, size)
        destination.buffer._validate_range(destination.offset, size)
        native_source: SDL.GPUTransferBufferLocation = SDL.GPUTransferBufferLocation(
            transfer_buffer=source.transfer_buffer._native_handle,
            offset=source.offset,
        )
        native_destination: SDL.GPUBufferRegion = SDL.GPUBufferRegion(
            buffer=destination.buffer._native_handle,
            offset=destination.offset,
            size=size,
        )
        SDL.UploadToGPUBuffer(handle, byref(native_source), byref(native_destination), cycle)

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
            ValueError: 용도가 DOWNLOAD가 아니거나 오프셋·크기가 범위를 벗어난 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._native_handle
        if destination.transfer_buffer.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼만 버퍼 다운로드에 사용할 수 있습니다.")

        source.buffer._validate_range(source.offset, size)
        destination.transfer_buffer._validate_range(destination.offset, size)
        native_source: SDL.GPUBufferRegion = SDL.GPUBufferRegion(
            buffer=source.buffer._native_handle,
            offset=source.offset,
            size=size,
        )
        native_destination: SDL.GPUTransferBufferLocation = SDL.GPUTransferBufferLocation(
            transfer_buffer=destination.transfer_buffer._native_handle,
            offset=destination.offset,
        )
        SDL.DownloadFromGPUBuffer(handle, byref(native_source), byref(native_destination))

    def copy_buffer(
        self,
        source: GPUBufferLocation,
        destination: GPUBufferLocation,
        size: int,
        *,
        cycle: bool = False,
    ) -> None:
        """GPU 버퍼의 지정 바이트 범위를 다른 GPU 버퍼로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 GPU 버퍼 위치
            destination: 데이터를 받을 대상 GPU 버퍼 위치
            size: 복사할 바이트 수
            cycle: 대상 버퍼가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 오프셋 또는 크기가 버퍼 범위를 벗어난 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._native_handle
        source.buffer._validate_range(source.offset, size)
        destination.buffer._validate_range(destination.offset, size)
        native_source: SDL.GPUBufferLocation = SDL.GPUBufferLocation(
            buffer=source.buffer._native_handle,
            offset=source.offset,
        )
        native_destination: SDL.GPUBufferLocation = SDL.GPUBufferLocation(
            buffer=destination.buffer._native_handle,
            offset=destination.offset,
        )
        SDL.CopyGPUBufferToBuffer(handle, byref(native_source), byref(native_destination), size, cycle)

    def upload_texture(
        self,
        source: GPUTextureTransferInfo,
        destination: GPUTextureLocation,
        size: tuple[int, int, int],
        *,
        cycle: bool = False,
    ) -> None:
        """전송 버퍼의 픽셀 데이터를 GPU 텍스처 영역으로 업로드합니다.

        Args:
            source: 픽셀 데이터를 보관한 업로드용 전송 정보
            destination: 데이터를 기록할 텍스처 시작 위치
            size: 업로드할 영역의 (너비, 높이, 깊이) 픽셀 크기
            cycle: 대상 텍스처가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 전송 버퍼 용도·오프셋 또는 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._native_handle
        if source.transfer_buffer.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼만 텍스처 업로드에 사용할 수 있습니다.")

        self._validate_transfer_info(source)
        self._validate_texture_region(destination, size)
        width, height, depth = size
        native_source: SDL.GPUTextureTransferInfo = SDL.GPUTextureTransferInfo(
            transfer_buffer=source.transfer_buffer._native_handle,
            offset=source.offset,
            pixels_per_row=source.pixels_per_row,
            rows_per_layer=source.rows_per_layer,
        )
        native_destination: SDL.GPUTextureRegion = SDL.GPUTextureRegion(
            texture=destination.texture._native_handle,
            mip_level=destination.mip_level,
            layer=destination.layer,
            x=destination.x,
            y=destination.y,
            z=destination.z,
            w=width,
            h=height,
            d=depth,
        )
        SDL.UploadToGPUTexture(handle, byref(native_source), byref(native_destination), cycle)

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
        """
        handle: SDL.GPUCopyPass = self._native_handle
        if destination.transfer_buffer.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼만 텍스처 다운로드에 사용할 수 있습니다.")

        self._validate_transfer_info(destination)
        self._validate_texture_region(source, size)
        width, height, depth = size
        native_source: SDL.GPUTextureRegion = SDL.GPUTextureRegion(
            texture=source.texture._native_handle,
            mip_level=source.mip_level,
            layer=source.layer,
            x=source.x,
            y=source.y,
            z=source.z,
            w=width,
            h=height,
            d=depth,
        )
        native_destination: SDL.GPUTextureTransferInfo = SDL.GPUTextureTransferInfo(
            transfer_buffer=destination.transfer_buffer._native_handle,
            offset=destination.offset,
            pixels_per_row=destination.pixels_per_row,
            rows_per_layer=destination.rows_per_layer,
        )
        SDL.DownloadFromGPUTexture(handle, byref(native_source), byref(native_destination))

    def copy_texture(
        self,
        source: GPUTextureLocation,
        destination: GPUTextureLocation,
        size: tuple[int, int, int],
        *,
        cycle: bool = False,
    ) -> None:
        """원본 텍스처 영역을 대상 텍스처의 지정 위치로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 텍스처 시작 위치
            destination: 데이터를 기록할 대상 텍스처 시작 위치
            size: 복사할 영역의 (너비, 높이, 깊이) 픽셀 크기
            cycle: 대상 텍스처가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 텍스처 영역이 유효하지 않은 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._native_handle
        self._validate_texture_region(source, size)
        self._validate_texture_region(destination, size)
        width, height, depth = size
        native_source: SDL.GPUTextureLocation = SDL.GPUTextureLocation(
            texture=source.texture._native_handle,
            mip_level=source.mip_level,
            layer=source.layer,
            x=source.x,
            y=source.y,
            z=source.z,
        )
        native_destination: SDL.GPUTextureLocation = SDL.GPUTextureLocation(
            texture=destination.texture._native_handle,
            mip_level=destination.mip_level,
            layer=destination.layer,
            x=destination.x,
            y=destination.y,
            z=destination.z,
        )
        SDL.CopyGPUTextureToTexture(
            handle, byref(native_source), byref(native_destination), width, height, depth, cycle
        )

    @override
    def _end(self) -> None:
        handle: SDL.GPUCopyPass = self._native_handle
        self._handle = None
        SDL.EndGPUCopyPass(handle)

    @staticmethod
    def _validate_transfer_info(info: GPUTextureTransferInfo) -> None:
        if info.offset < 0 or info.offset >= info.transfer_buffer.size:
            raise ValueError("전송 버퍼 오프셋이 유효 범위를 벗어났습니다.")

        if info.pixels_per_row < 0 or info.rows_per_layer < 0:
            raise ValueError("전송 버퍼 행 간격과 레이어 행 수는 0 이상이어야 합니다.")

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
