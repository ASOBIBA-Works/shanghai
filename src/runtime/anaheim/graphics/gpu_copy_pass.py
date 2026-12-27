"""활성 SDL3 GPU 복사 패스의 버퍼·텍스처 전송 및 복사 기능을 제공합니다."""

from __future__ import annotations

from ctypes import byref
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_pass_base import GPUPassBase

if TYPE_CHECKING:
    from .gpu_buffer import GPUBuffer
    from .gpu_command_buffer import GPUCommandBuffer
    from .gpu_texture import GPUTexture2D
    from .gpu_transfer_buffer import GPUTransferBuffer


class GPUCopyPass(GPUPassBase):
    """전송 버퍼와 GPU 버퍼·텍스처 간의 업로드, 다운로드, 복사 명령을 기록합니다."""

    def __init__(self, command_buffer: GPUCommandBuffer, handle: SDL.GPUCopyPass) -> None:
        """활성 네이티브 복사 패스 핸들을 감싸 초기화합니다.

        Args:
            command_buffer: 해당 패스가 속한 GPU 명령 버퍼
            handle: SDL3 GPU 복사 패스 네이티브 핸들
        """
        super().__init__(command_buffer)
        self._handle: SDL.GPUCopyPass | None = handle

    def upload_buffer(
        self,
        source: GPUTransferBuffer,
        destination: GPUBuffer,
        size: int,
        *,
        source_offset: int = 0,
        destination_offset: int = 0,
        cycle: bool = False,
    ) -> None:
        """전송 버퍼 데이터를 GPU 버퍼로 업로드합니다.

        Args:
            source: 데이터를 읽을 업로드용 전송 버퍼
            destination: 데이터를 받을 GPU 버퍼
            size: 업로드할 바이트 수
            source_offset: 전송 버퍼 시작 기준 바이트 오프셋
            destination_offset: 대상 GPU 버퍼 시작 기준 바이트 오프셋
            cycle: 대상 버퍼가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 오프셋 또는 크기가 버퍼 범위를 벗어난 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._require_open()
        source._validate_range(source_offset, size)
        destination._validate_range(destination_offset, size)
        native_source: SDL.GPUTransferBufferLocation = SDL.GPUTransferBufferLocation(
            transfer_buffer=source._require_open(),
            offset=source_offset,
        )
        native_destination: SDL.GPUBufferRegion = SDL.GPUBufferRegion(
            buffer=destination._require_open(),
            offset=destination_offset,
            size=size,
        )
        SDL.UploadToGPUBuffer(handle, byref(native_source), byref(native_destination), cycle)

    def download_buffer(
        self,
        source: GPUBuffer,
        destination: GPUTransferBuffer,
        size: int,
        *,
        source_offset: int = 0,
        destination_offset: int = 0,
    ) -> None:
        """GPU 버퍼 데이터를 다운로드용 전송 버퍼로 복사합니다.

        Args:
            source: 데이터를 읽을 GPU 버퍼
            destination: 데이터를 받을 다운로드용 전송 버퍼
            size: 다운로드할 바이트 수
            source_offset: 원본 GPU 버퍼 시작 기준 바이트 오프셋
            destination_offset: 전송 버퍼 시작 기준 바이트 오프셋

        Raises:
            ValueError: 오프셋 또는 크기가 버퍼 범위를 벗어난 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._require_open()
        source._validate_range(source_offset, size)
        destination._validate_range(destination_offset, size)
        native_source: SDL.GPUBufferRegion = SDL.GPUBufferRegion(
            buffer=source._require_open(),
            offset=source_offset,
            size=size,
        )
        native_destination: SDL.GPUTransferBufferLocation = SDL.GPUTransferBufferLocation(
            transfer_buffer=destination._require_open(),
            offset=destination_offset,
        )
        SDL.DownloadFromGPUBuffer(handle, byref(native_source), byref(native_destination))

    def copy_buffer(
        self,
        source: GPUBuffer,
        destination: GPUBuffer,
        size: int,
        *,
        source_offset: int = 0,
        destination_offset: int = 0,
        cycle: bool = False,
    ) -> None:
        """GPU 버퍼의 지정 바이트 범위를 다른 GPU 버퍼로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 GPU 버퍼
            destination: 데이터를 받을 대상 GPU 버퍼
            size: 복사할 바이트 수
            source_offset: 원본 버퍼 시작 기준 바이트 오프셋
            destination_offset: 대상 버퍼 시작 기준 바이트 오프셋
            cycle: 대상 버퍼가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 오프셋 또는 크기가 버퍼 범위를 벗어난 경우
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._require_open()
        source._validate_range(source_offset, size)
        destination._validate_range(destination_offset, size)
        native_source: SDL.GPUBufferLocation = SDL.GPUBufferLocation(
            buffer=source._require_open(),
            offset=source_offset,
        )
        native_destination: SDL.GPUBufferLocation = SDL.GPUBufferLocation(
            buffer=destination._require_open(),
            offset=destination_offset,
        )
        SDL.CopyGPUBufferToBuffer(handle, byref(native_source), byref(native_destination), size, cycle)

    def upload_texture(
        self,
        source: GPUTransferBuffer,
        destination: GPUTexture2D,
        width: int,
        height: int,
        *,
        source_offset: int = 0,
        destination_x: int = 0,
        destination_y: int = 0,
        mip_level: int = 0,
        layer: int = 0,
        pixels_per_row: int = 0,
        rows_per_layer: int = 0,
        cycle: bool = False,
    ) -> None:
        """전송 버퍼의 픽셀 데이터를 2차원 GPU 텍스처로 업로드합니다.

        Args:
            source: 픽셀 데이터를 보관한 업로드용 전송 버퍼
            destination: 픽셀 데이터를 받을 2차원 GPU 텍스처
            width: 업로드할 영역의 픽셀 너비
            height: 업로드할 영역의 픽셀 높이
            source_offset: 전송 버퍼 시작 기준 바이트 오프셋
            destination_x: 대상 텍스처의 시작 X 픽셀 좌표
            destination_y: 대상 텍스처의 시작 Y 픽셀 좌표
            mip_level: 대상 밉맵 레벨
            layer: 대상 텍스처 배열 레이어
            pixels_per_row: 전송 버퍼 행 간격(0이면 width 사용)
            rows_per_layer: 전송 버퍼 레이어 행 수(0이면 height 사용)
            cycle: 대상 텍스처가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._require_open()
        native_source: SDL.GPUTextureTransferInfo = SDL.GPUTextureTransferInfo(
            transfer_buffer=source._require_open(),
            offset=source_offset,
            pixels_per_row=pixels_per_row,
            rows_per_layer=rows_per_layer,
        )
        native_destination: SDL.GPUTextureRegion = SDL.GPUTextureRegion(
            texture=destination._require_open(),
            mip_level=mip_level,
            layer=layer,
            x=destination_x,
            y=destination_y,
            z=0,
            w=width,
            h=height,
            d=1,
        )
        SDL.UploadToGPUTexture(handle, byref(native_source), byref(native_destination), cycle)

    def download_texture(
        self,
        source: GPUTexture2D,
        destination: GPUTransferBuffer,
        width: int,
        height: int,
        *,
        source_x: int = 0,
        source_y: int = 0,
        mip_level: int = 0,
        layer: int = 0,
        destination_offset: int = 0,
        pixels_per_row: int = 0,
        rows_per_layer: int = 0,
    ) -> None:
        """2차원 GPU 텍스처 영역을 다운로드용 전송 버퍼로 복사합니다.

        Args:
            source: 픽셀 데이터를 읽을 2차원 GPU 텍스처
            destination: 픽셀 데이터를 받을 다운로드용 전송 버퍼
            width: 다운로드할 영역의 픽셀 너비
            height: 다운로드할 영역의 픽셀 높이
            source_x: 원본 텍스처의 시작 X 픽셀 좌표
            source_y: 원본 텍스처의 시작 Y 픽셀 좌표
            mip_level: 원본 밉맵 레벨
            layer: 원본 텍스처 배열 레이어
            destination_offset: 전송 버퍼 시작 기준 바이트 오프셋
            pixels_per_row: 전송 버퍼 행 간격(0이면 width 사용)
            rows_per_layer: 전송 버퍼 레이어 행 수(0이면 height 사용)

        Raises:
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._require_open()
        native_source: SDL.GPUTextureRegion = SDL.GPUTextureRegion(
            texture=source._require_open(),
            mip_level=mip_level,
            layer=layer,
            x=source_x,
            y=source_y,
            z=0,
            w=width,
            h=height,
            d=1,
        )
        native_destination: SDL.GPUTextureTransferInfo = SDL.GPUTextureTransferInfo(
            transfer_buffer=destination._require_open(),
            offset=destination_offset,
            pixels_per_row=pixels_per_row,
            rows_per_layer=rows_per_layer,
        )
        SDL.DownloadFromGPUTexture(handle, byref(native_source), byref(native_destination))

    def copy_texture(
        self,
        source: GPUTexture2D,
        destination: GPUTexture2D,
        width: int,
        height: int,
        *,
        source_x: int = 0,
        source_y: int = 0,
        destination_x: int = 0,
        destination_y: int = 0,
        source_mip_level: int = 0,
        destination_mip_level: int = 0,
        source_layer: int = 0,
        destination_layer: int = 0,
        cycle: bool = False,
    ) -> None:
        """원본 텍스처 영역을 대상 텍스처의 지정 위치로 복사합니다.

        Args:
            source: 데이터를 읽을 원본 2차원 텍스처
            destination: 데이터를 받을 대상 2차원 텍스처
            width: 복사할 영역의 픽셀 너비
            height: 복사할 영역의 픽셀 높이
            source_x: 원본 텍스처의 시작 X 픽셀 좌표
            source_y: 원본 텍스처의 시작 Y 픽셀 좌표
            destination_x: 대상 텍스처의 시작 X 픽셀 좌표
            destination_y: 대상 텍스처의 시작 Y 픽셀 좌표
            source_mip_level: 원본 밉맵 레벨
            destination_mip_level: 대상 밉맵 레벨
            source_layer: 원본 텍스처 배열 레이어
            destination_layer: 대상 텍스처 배열 레이어
            cycle: 대상 텍스처가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            RuntimeError: 패스가 종료되었거나 리소스가 해제된 경우
        """
        handle: SDL.GPUCopyPass = self._require_open()
        native_source: SDL.GPUTextureLocation = SDL.GPUTextureLocation(
            texture=source._require_open(),
            mip_level=source_mip_level,
            layer=source_layer,
            x=source_x,
            y=source_y,
            z=0,
        )
        native_destination: SDL.GPUTextureLocation = SDL.GPUTextureLocation(
            texture=destination._require_open(),
            mip_level=destination_mip_level,
            layer=destination_layer,
            x=destination_x,
            y=destination_y,
            z=0,
        )
        SDL.CopyGPUTextureToTexture(handle, byref(native_source), byref(native_destination), width, height, 1, cycle)

    @override
    def _end(self) -> None:
        handle: SDL.GPUCopyPass = self._require_open()
        self._handle = None
        self._is_ended = True
        SDL.EndGPUCopyPass(handle)

    def _require_open(self) -> SDL.GPUCopyPass:
        self._validate_recording()
        if self._handle is None:
            raise RuntimeError("복사 패스가 이미 종료되었습니다.")

        return self._handle
