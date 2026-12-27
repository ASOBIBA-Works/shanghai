"""CPU와 GPU 간 데이터 전송용 SDL3 전송 버퍼를 정의합니다."""

from __future__ import annotations

from ctypes import Array, c_char, memmove
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .._dependencies._sdl3_helpers import _get_sdl_error
from .gpu_resource import GPUResource, _validate_byte_range

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


class GPUTransferBufferUsage(Enum):
    """전송 버퍼의 데이터 이동 방향을 정의합니다."""

    UPLOAD = auto()
    """CPU에서 GPU로 데이터를 올리는 용도를 의미합니다."""

    DOWNLOAD = auto()
    """GPU에서 CPU로 데이터를 내려받는 용도를 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUTransferBufferUsage:
        if value == int(SDL.GPU_TRANSFERBUFFERUSAGE_UPLOAD):
            return cls.UPLOAD

        if value == int(SDL.GPU_TRANSFERBUFFERUSAGE_DOWNLOAD):
            return cls.DOWNLOAD

        raise ValueError(f"지원하지 않는 SDL3 전송 버퍼 용도 값입니다: {value}")

    def _to_sdl(self) -> int:
        if self is GPUTransferBufferUsage.DOWNLOAD:
            return int(SDL.GPU_TRANSFERBUFFERUSAGE_DOWNLOAD)

        return int(SDL.GPU_TRANSFERBUFFERUSAGE_UPLOAD)


@dataclass(frozen=True, slots=True)
class GPUTransferBufferOptions:
    """전송 버퍼 생성 옵션을 정의합니다."""

    usage: GPUTransferBufferUsage
    """전송 버퍼 사용 방향."""

    size: int
    """전송 버퍼의 바이트 크기."""


class GPUTransferBuffer(GPUResource):
    """CPU 매핑을 통해 GPU 업로드·다운로드 데이터를 보관합니다."""

    def __init__(self, handle: SDL.GPUTransferBuffer, options: GPUTransferBufferOptions) -> None:
        """생성된 네이티브 전송 버퍼 핸들을 감싸 초기화합니다.

        Args:
            handle: SDL3 GPU 전송 버퍼 네이티브 핸들
            options: 전송 방향과 전체 바이트 크기 옵션
        """
        self._handle: SDL.GPUTransferBuffer | None = handle
        self._options: GPUTransferBufferOptions = options

    @property
    def size(self) -> int:
        """전송 버퍼의 전체 바이트 크기를 반환합니다."""
        return self._options.size

    @property
    def usage(self) -> GPUTransferBufferUsage:
        """전송 버퍼의 사용 방향을 반환합니다."""
        return self._options.usage

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 전송 버퍼 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    def write(self, device: GPUDevice, data: bytes, *, offset: int = 0, cycle: bool = False) -> None:
        """업로드 전송 버퍼를 매핑해 바이트 데이터를 기록합니다.

        Args:
            device: 해당 전송 버퍼를 생성한 GPU 장치
            data: 전송 버퍼에 복사할 바이트 데이터
            offset: 쓰기를 시작할 바이트 오프셋
            cycle: 기존 버퍼가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 용도가 UPLOAD가 아니거나 범위가 버퍼 크기를 벗어난 경우
            RuntimeError: 버퍼 매핑에 실패했거나 이미 해제된 경우
        """
        if self._options.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼에만 데이터를 기록할 수 있습니다.")

        size: int = len(data)
        self._validate_range(offset, size)
        native_device: SDL.GPUDevice = device._native_handle
        handle: SDL.GPUTransferBuffer = self._native_handle
        address: int | None = SDL.MapGPUTransferBuffer(native_device, handle, cycle)
        if not address:
            raise RuntimeError(f"GPU 전송 버퍼 매핑에 실패했습니다. {_get_sdl_error()}")

        try:
            memmove(address + offset, data, size)
        finally:
            SDL.UnmapGPUTransferBuffer(native_device, handle)

    def read(self, device: GPUDevice, size: int, *, offset: int = 0) -> bytes:
        """다운로드 전송 버퍼를 매핑해 바이트 데이터를 읽어 옵니다.

        Args:
            device: 해당 전송 버퍼를 생성한 GPU 장치
            size: 읽어 올 바이트 수
            offset: 읽기를 시작할 바이트 오프셋

        Returns:
            전송 버퍼에서 복사한 바이트 데이터

        Raises:
            ValueError: 용도가 DOWNLOAD가 아니거나 범위가 버퍼 크기를 벗어난 경우
            RuntimeError: 버퍼 매핑에 실패했거나 이미 해제된 경우
        """
        if self._options.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼에서만 데이터를 읽을 수 있습니다.")

        self._validate_range(offset, size)
        native_device: SDL.GPUDevice = device._native_handle
        handle: SDL.GPUTransferBuffer = self._native_handle
        address: int | None = SDL.MapGPUTransferBuffer(native_device, handle, False)
        if not address:
            raise RuntimeError(f"GPU 전송 버퍼 매핑에 실패했습니다. {_get_sdl_error()}")

        try:
            destination: bytearray = bytearray(size)
            buffer: Array[c_char] = (c_char * size).from_buffer(destination)
            memmove(buffer, address + offset, size)
            return bytes(destination)
        finally:
            SDL.UnmapGPUTransferBuffer(native_device, handle)

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 GPU 전송 버퍼 핸들을 해제합니다.

        Args:
            device: 해당 전송 버퍼를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            매핑 중이거나 복사 패스가 참조 중인 동안에는 해제하지 않아야 합니다.
        """
        handle: SDL.GPUTransferBuffer | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUTransferBuffer(device._native_handle, handle)
        self._handle = None

    @property
    def _native_handle(self) -> SDL.GPUTransferBuffer:
        if self._handle is None:
            raise RuntimeError("GPU 전송 버퍼가 이미 해제되었습니다.")

        return self._handle

    def _validate_range(self, offset: int, size: int) -> None:
        _validate_byte_range(self._options.size, offset, size, "전송 버퍼")
