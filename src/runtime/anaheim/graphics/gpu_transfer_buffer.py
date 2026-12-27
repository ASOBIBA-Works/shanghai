"""CPU와 GPU 간 데이터 전송용 SDL3 전송 버퍼를 정의합니다."""

from __future__ import annotations

from ctypes import Array, c_char, memmove
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from ..platform.display import _get_sdl_error
from .gpu_resource import GPUResource

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


class GPUTransferBufferUsage(Enum):
    """전송 버퍼의 데이터 이동 방향을 정의합니다."""

    UPLOAD = auto()
    """CPU에서 GPU로 데이터를 올리는 용도를 의미합니다."""

    DOWNLOAD = auto()
    """GPU에서 CPU로 데이터를 내려받는 용도를 의미합니다."""


@dataclass(frozen=True, slots=True)
class GPUTransferBufferCreateInfo:
    """전송 버퍼 생성 정보를 정의합니다."""

    usage: GPUTransferBufferUsage
    """전송 버퍼 사용 방향."""

    size: int
    """전송 버퍼의 바이트 크기."""


class GPUTransferBuffer(GPUResource):
    """CPU 매핑을 통해 GPU 업로드·다운로드 데이터를 보관합니다."""

    def __init__(
        self,
        device: GPUDevice,
        handle: SDL.GPUTransferBuffer,
        size: int,
        usage: GPUTransferBufferUsage,
    ) -> None:
        """생성된 네이티브 전송 버퍼 핸들을 감싸 초기화합니다.

        Args:
            device: 해당 전송 버퍼를 소유하는 GPU 장치
            handle: SDL3 GPU 전송 버퍼 네이티브 핸들
            size: 전송 버퍼의 전체 바이트 크기
            usage: 업로드·다운로드 사용 방향
        """
        super().__init__(device)
        self._handle: SDL.GPUTransferBuffer | None = handle
        self._size: int = size
        self._usage: GPUTransferBufferUsage = usage

    @property
    def size(self) -> int:
        """전송 버퍼의 전체 바이트 크기를 반환합니다."""
        return self._size

    @property
    def usage(self) -> GPUTransferBufferUsage:
        """전송 버퍼의 사용 방향을 반환합니다."""
        return self._usage

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 전송 버퍼 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    def write(self, data: bytes, *, offset: int = 0, cycle: bool = False) -> None:
        """업로드 전송 버퍼를 매핑해 바이트 데이터를 기록합니다.

        Args:
            data: 전송 버퍼에 복사할 바이트 데이터
            offset: 쓰기를 시작할 바이트 오프셋
            cycle: 기존 버퍼가 사용 중일 때 새 내부 버퍼로 순환할지 여부

        Raises:
            ValueError: 용도가 UPLOAD가 아니거나 범위가 버퍼 크기를 벗어난 경우
            RuntimeError: 버퍼 매핑에 실패했거나 이미 해제된 경우
        """
        if self._usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼에만 데이터를 기록할 수 있습니다.")

        size: int = len(data)
        self._validate_range(offset, size)
        device: SDL.GPUDevice = self._device._require_open()
        handle: SDL.GPUTransferBuffer = self._require_open()
        address: int | None = SDL.MapGPUTransferBuffer(device, handle, cycle)
        if not address:
            raise RuntimeError(f"GPU 전송 버퍼 매핑에 실패했습니다. {_get_sdl_error()}")

        try:
            memmove(address + offset, data, size)
        finally:
            SDL.UnmapGPUTransferBuffer(device, handle)

    def read(self, size: int, *, offset: int = 0) -> bytes:
        """다운로드 전송 버퍼를 매핑해 바이트 데이터를 읽어 옵니다.

        Args:
            size: 읽어 올 바이트 수
            offset: 읽기를 시작할 바이트 오프셋

        Returns:
            전송 버퍼에서 복사한 바이트 데이터

        Raises:
            ValueError: 용도가 DOWNLOAD가 아니거나 범위가 버퍼 크기를 벗어난 경우
            RuntimeError: 버퍼 매핑에 실패했거나 이미 해제된 경우
        """
        if self._usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼에서만 데이터를 읽을 수 있습니다.")

        self._validate_range(offset, size)
        device: SDL.GPUDevice = self._device._require_open()
        handle: SDL.GPUTransferBuffer = self._require_open()
        address: int | None = SDL.MapGPUTransferBuffer(device, handle, False)
        if not address:
            raise RuntimeError(f"GPU 전송 버퍼 매핑에 실패했습니다. {_get_sdl_error()}")

        try:
            destination: bytearray = bytearray(size)
            buffer: Array[c_char] = (c_char * size).from_buffer(destination)
            memmove(buffer, address + offset, size)
            return bytes(destination)
        finally:
            SDL.UnmapGPUTransferBuffer(device, handle)

    @override
    def close(self) -> None:
        """네이티브 GPU 전송 버퍼 핸들을 해제합니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            매핑 중이거나 복사 패스가 참조 중인 동안에는 해제하지 않아야 합니다.
        """
        handle: SDL.GPUTransferBuffer | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUTransferBuffer(self._device._require_open(), handle)
        self._handle = None

    def _require_open(self) -> SDL.GPUTransferBuffer:
        if self._handle is None:
            raise RuntimeError("GPU 전송 버퍼가 이미 해제되었습니다.")

        return self._handle

    def _validate_range(self, offset: int, size: int) -> None:
        if offset < 0 or size <= 0 or offset + size > self._size:
            raise ValueError("전송 버퍼 오프셋 또는 크기가 유효 범위를 벗어났습니다.")


def _to_sdl_transfer_buffer_usage(usage: GPUTransferBufferUsage) -> int:
    if usage is GPUTransferBufferUsage.DOWNLOAD:
        return int(SDL.GPU_TRANSFERBUFFERUSAGE_DOWNLOAD)

    return int(SDL.GPU_TRANSFERBUFFERUSAGE_UPLOAD)
