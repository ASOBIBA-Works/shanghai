"""CPU와 GPU 간 데이터 전송용 전송 버퍼를 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, cast, override

import wgpu

from .gpu_resource import (
    GPUResource,
    _align_copy_size,
    _validate_byte_range,
    _validate_copy_alignment,
    _write_native_buffer,
)

if TYPE_CHECKING:
    from .._dependencies import SDL
    from .gpu_device import GPUDevice


class GPUTransferBufferUsage(Enum):
    """전송 버퍼의 데이터 이동 방향을 정의합니다."""

    UPLOAD = auto()
    """CPU에서 GPU로 데이터를 올리는 용도를 의미합니다."""

    DOWNLOAD = auto()
    """GPU에서 CPU로 데이터를 내려받는 용도를 의미합니다."""

    def _to_wgpu(self) -> int:
        if self is GPUTransferBufferUsage.DOWNLOAD:
            return wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST

        # 매핑하면 GPU가 이전 작업을 마칠 때까지 멈추므로 큐를 통해 기록할 수 있도록 COPY_DST를 지정합니다.
        return wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST


@dataclass(frozen=True, slots=True)
class GPUTransferBufferOptions:
    """전송 버퍼 생성 옵션을 정의합니다."""

    usage: GPUTransferBufferUsage
    """전송 버퍼 사용 방향."""

    size: int
    """전송 버퍼의 바이트 크기."""


class GPUTransferBuffer(GPUResource):
    """CPU와 GPU 사이에서 업로드·다운로드할 데이터를 보관합니다."""

    def __init__(self, handle: wgpu.GPUBuffer, options: GPUTransferBufferOptions) -> None:
        """생성된 네이티브 전송 버퍼 핸들을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 버퍼
            options: 전송 방향과 전체 바이트 크기 옵션
        """
        self._handle: wgpu.GPUBuffer | None = handle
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

    def write(self, device: GPUDevice, data: bytes, *, offset: int = 0) -> None:
        """업로드 전송 버퍼에 바이트 데이터를 기록합니다.

        Args:
            device: 해당 전송 버퍼를 생성한 GPU 장치
            data: 전송 버퍼에 복사할 바이트 데이터
            offset: 쓰기를 시작할 바이트 오프셋

        Raises:
            ValueError: 용도가 UPLOAD가 아니거나 범위 또는 정렬이 유효하지 않은 경우
            RuntimeError: 쓰기에 실패했거나 버퍼 또는 장치가 이미 해제된 경우

        Note:
            오프셋은 4의 배수여야 하며, 버퍼 끝까지 기록하는 경우가 아니면 데이터 크기도 4의 배수여야 합니다.
            기록한 내용은 이후 제출하는 명령 버퍼부터 반영됩니다.
        """
        if self._options.usage is not GPUTransferBufferUsage.UPLOAD:
            raise ValueError("업로드용 전송 버퍼에만 데이터를 기록할 수 있습니다.")

        self._validate_copy_range(offset, len(data))
        _write_native_buffer(device, self._native_buffer, offset, data)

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
            RuntimeError: 버퍼 매핑에 실패했거나 버퍼 또는 장치가 이미 해제된 경우

        Note:
            해당 버퍼로 복사하는 명령이 이미 제출되었다면 완료될 때까지 대기합니다.
        """
        if self._options.usage is not GPUTransferBufferUsage.DOWNLOAD:
            raise ValueError("다운로드용 전송 버퍼에서만 데이터를 읽을 수 있습니다.")

        self._validate_range(offset, size)
        if not device.is_valid:
            raise RuntimeError("GPU 장치가 이미 종료되었습니다.")

        buffer: wgpu.GPUBuffer = self._native_buffer
        # wgpu 매핑은 시작 오프셋에 8바이트, 크기에 4바이트 정렬을 요구하므로 요청 범위를 포함하도록 넓힙니다.
        start: int = offset // 8 * 8
        mapped_size: int = _align_copy_size(offset + size - start)
        try:
            buffer.map_sync(wgpu.MapMode.READ, start, mapped_size)
        except (wgpu.GPUError, RuntimeError) as error:
            raise RuntimeError(f"GPU 전송 버퍼 매핑에 실패했습니다. {error}") from error

        try:
            # wgpu의 반환 타입 힌트가 object를 포함하지만 실제로는 항상 memoryview를 반환합니다.
            mapped: memoryview = cast(memoryview, buffer.read_mapped(start, mapped_size))
            return bytes(mapped[offset - start : offset - start + size])
        finally:
            buffer.unmap()

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 GPU 전송 버퍼 핸들을 해제합니다.

        Args:
            device: 해당 전송 버퍼를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 버퍼를 참조하는 명령 버퍼를 제출하거나 취소하기 전에는 해제하지 않아야 합니다.
        """
        handle: wgpu.GPUBuffer | None = self._handle
        if handle is None:
            return

        handle.destroy()
        self._handle = None

    @property
    def _native_buffer(self) -> wgpu.GPUBuffer:
        if self._handle is None:
            raise RuntimeError("GPU 전송 버퍼가 이미 해제되었습니다.")

        return self._handle

    @property
    def _native_handle(self) -> SDL.GPUTransferBuffer:
        # SDL 버퍼를 요구하는 미이전 코드에 wgpu 버퍼가 전달되지 않도록 여기서 차단합니다.
        if self._handle is None:
            raise RuntimeError("GPU 전송 버퍼가 이미 해제되었습니다.")

        raise NotImplementedError("아직 wgpu로 이전되지 않은 GPU 기능입니다.")

    def _validate_range(self, offset: int, size: int) -> None:
        _validate_byte_range(self._options.size, offset, size, "전송 버퍼")

    def _validate_copy_range(self, offset: int, size: int) -> None:
        self._validate_range(offset, size)
        _validate_copy_alignment(self._options.size, offset, size, "전송 버퍼")
