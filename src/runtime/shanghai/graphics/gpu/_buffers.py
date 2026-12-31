"""GPU 버퍼, 전송 버퍼, 메시와 버퍼 정렬·쓰기 헬퍼를 제공합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from typing import TYPE_CHECKING, Final, cast, override

import wgpu

from ._base import GPUResource

if TYPE_CHECKING:
    from ._device import GPUDevice


_COPY_ALIGNMENT: Final[int] = 4
"""wgpu가 버퍼 쓰기와 복사의 오프셋·크기에 요구하는 바이트 정렬."""


def _validate_byte_range(total_size: int, offset: int, size: int, label: str) -> None:
    if offset < 0 or size <= 0 or offset + size > total_size:
        raise ValueError(f"{label} 오프셋 또는 크기가 유효 범위를 벗어났습니다.")


def _align_copy_size(size: int) -> int:
    return (size + _COPY_ALIGNMENT - 1) // _COPY_ALIGNMENT * _COPY_ALIGNMENT


def _validate_copy_alignment(total_size: int, offset: int, size: int, label: str) -> None:
    if offset % _COPY_ALIGNMENT != 0:
        raise ValueError(f"{label} 오프셋은 {_COPY_ALIGNMENT}의 배수여야 합니다.")

    # 버퍼 끝에 닿는 범위는 늘어난 바이트가 할당 시 확보한 여유 공간에 들어가므로 정렬되지 않아도 됩니다.
    if size % _COPY_ALIGNMENT != 0 and offset + size != total_size:
        raise ValueError(f"{label} 끝까지 쓰지 않는 크기는 {_COPY_ALIGNMENT}의 배수여야 합니다.")


def _write_native_buffer(device: GPUDevice, buffer: wgpu.GPUBuffer, offset: int, data: bytes) -> None:
    padded: bytes = data.ljust(_align_copy_size(len(data)), b"\0")
    try:
        device._native_device.queue.write_buffer(buffer, offset, padded)
    except wgpu.GPUError as error:
        raise RuntimeError(f"GPU 버퍼 쓰기에 실패했습니다. {error}") from error


class GPUIndexElementSize(Enum):
    """인덱스 버퍼 원소의 비트 크기를 정의합니다."""

    UINT16 = auto()
    """16비트 부호 없는 정수 인덱스를 의미합니다."""

    UINT32 = auto()
    """32비트 부호 없는 정수 인덱스를 의미합니다."""

    @property
    def byte_size(self) -> int:
        """인덱스 하나가 차지하는 바이트 크기를 반환합니다."""
        return 2 if self is GPUIndexElementSize.UINT16 else 4

    def _to_wgpu(self) -> str:
        match self:
            case GPUIndexElementSize.UINT16:
                return "uint16"
            case GPUIndexElementSize.UINT32:
                return "uint32"


class GPUBufferUsage(IntFlag):
    """GPU 버퍼의 사용 용도 플래그를 정의합니다."""

    VERTEX = 1 << 0
    """정점 버퍼 용도를 의미합니다."""

    INDEX = 1 << 1
    """인덱스 버퍼 용도를 의미합니다."""

    INDIRECT = 1 << 2
    """간접 그리기/디스패치 인자 버퍼 용도를 의미합니다."""

    GRAPHICS_STORAGE_READ = 1 << 3
    """그래픽스 셰이더 읽기 전용 저장 버퍼 용도를 의미합니다."""

    COMPUTE_STORAGE_READ = 1 << 4
    """컴퓨트 셰이더 읽기 전용 저장 버퍼 용도를 의미합니다."""

    COMPUTE_STORAGE_WRITE = 1 << 5
    """컴퓨트 셰이더 읽기/쓰기 저장 버퍼 용도를 의미합니다."""

    def _to_wgpu(self) -> int:
        # 복사 용도를 따로 선언하지 않는 공개 API에서도 복사 패스를 쓸 수 있도록 항상 허용합니다.
        result: int = wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        if self & GPUBufferUsage.VERTEX:
            result |= wgpu.BufferUsage.VERTEX
        if self & GPUBufferUsage.INDEX:
            result |= wgpu.BufferUsage.INDEX
        if self & GPUBufferUsage.INDIRECT:
            result |= wgpu.BufferUsage.INDIRECT

        storage: GPUBufferUsage = (
            GPUBufferUsage.GRAPHICS_STORAGE_READ
            | GPUBufferUsage.COMPUTE_STORAGE_READ
            | GPUBufferUsage.COMPUTE_STORAGE_WRITE
        )
        if self & storage:
            result |= wgpu.BufferUsage.STORAGE

        return result


@dataclass(frozen=True, slots=True)
class GPUBufferOptions:
    """GPU 버퍼 생성 옵션을 정의합니다."""

    usage: GPUBufferUsage
    """버퍼 사용 용도 플래그."""

    size: int
    """생성할 버퍼의 바이트 크기."""


class GPUBuffer(GPUResource):
    """GPU 장치 메모리에 할당된 버퍼의 수명과 속성 조회 기능을 제공합니다."""

    def __init__(self, handle: wgpu.GPUBuffer, options: GPUBufferOptions) -> None:
        """생성된 네이티브 버퍼 핸들을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 버퍼
            options: 버퍼 크기와 사용 용도 플래그 옵션
        """
        self._handle: wgpu.GPUBuffer | None = handle
        self._options: GPUBufferOptions = options

    @property
    def size(self) -> int:
        """버퍼의 전체 바이트 크기를 반환합니다."""
        return self._options.size

    @property
    def usage(self) -> GPUBufferUsage:
        """버퍼에 지정된 사용 용도 플래그를 반환합니다."""
        return self._options.usage

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 버퍼 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 GPU 버퍼 핸들을 해제합니다.

        Args:
            device: 해당 버퍼를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 버퍼를 참조하는 GPU 작업이 완료된 뒤 호출해야 합니다.
        """
        handle: wgpu.GPUBuffer | None = self._handle
        if handle is None:
            return

        handle.destroy()
        self._handle = None

    @property
    def _native_buffer(self) -> wgpu.GPUBuffer:
        if self._handle is None:
            raise RuntimeError("GPU 버퍼가 이미 해제되었습니다.")

        return self._handle

    def _validate_range(self, offset: int, size: int) -> None:
        _validate_byte_range(self._options.size, offset, size, "버퍼")

    def _validate_copy_range(self, offset: int, size: int) -> None:
        self._validate_range(offset, size)
        _validate_copy_alignment(self._options.size, offset, size, "버퍼")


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

    def _validate_range(self, offset: int, size: int) -> None:
        _validate_byte_range(self._options.size, offset, size, "전송 버퍼")

    def _validate_copy_range(self, offset: int, size: int) -> None:
        self._validate_range(offset, size)
        _validate_copy_alignment(self._options.size, offset, size, "전송 버퍼")


@dataclass(frozen=True, slots=True)
class GPUMeshOptions:
    """GPU 메시 초기화에 필요한 버퍼 옵션을 정의합니다."""

    vertex_buffer: GPUBuffer
    """정점 데이터를 보관하는 GPU 버퍼."""

    vertex_stride: int
    """정점 하나의 바이트 간격."""

    index_buffer: GPUBuffer
    """인덱스 데이터를 보관하는 GPU 버퍼."""

    index_element_size: GPUIndexElementSize
    """인덱스 원소 크기."""


class GPUMesh(GPUResource):
    """그리기에 사용하는 정점·인덱스 버퍼 쌍의 소유권과 수명을 관리합니다."""

    def __init__(self, options: GPUMeshOptions) -> None:
        """기존 정점·인덱스 버퍼 옵션으로 GPU 메시를 초기화합니다.

        Args:
            options: 정점·인덱스 버퍼와 간격, 인덱스 크기 옵션

        Raises:
            ValueError: 버퍼 크기가 간격 또는 인덱스 크기의 배수가 아닌 경우
        """
        if options.vertex_stride <= 0 or options.vertex_buffer.size % options.vertex_stride != 0:
            raise ValueError("정점 버퍼 크기가 정점 간격의 양의 배수가 아닙니다.")

        element_bytes: int = options.index_element_size.byte_size
        if options.index_buffer.size % element_bytes != 0:
            raise ValueError("인덱스 버퍼 크기가 인덱스 원소 크기의 배수가 아닙니다.")

        self._vertex_buffer: GPUBuffer = options.vertex_buffer
        self._vertex_stride: int = options.vertex_stride
        self._index_buffer: GPUBuffer = options.index_buffer
        self._index_element_size: GPUIndexElementSize = options.index_element_size

    @property
    def vertex_buffer(self) -> GPUBuffer:
        """메시의 정점 GPU 버퍼를 반환합니다."""
        return self._vertex_buffer

    @property
    def vertex_stride(self) -> int:
        """정점 하나의 바이트 간격을 반환합니다."""
        return self._vertex_stride

    @property
    def vertex_count(self) -> int:
        """메시의 전체 정점 수를 반환합니다."""
        return self._vertex_buffer.size // self._vertex_stride

    @property
    def index_buffer(self) -> GPUBuffer:
        """메시의 인덱스 GPU 버퍼를 반환합니다."""
        return self._index_buffer

    @property
    def index_element_size(self) -> GPUIndexElementSize:
        """인덱스 원소의 비트 크기를 반환합니다."""
        return self._index_element_size

    @property
    def index_count(self) -> int:
        """메시의 전체 인덱스 수를 반환합니다."""
        return self._index_buffer.size // self._index_element_size.byte_size

    @property
    @override
    def is_valid(self) -> bool:
        """메시의 정점·인덱스 버퍼가 모두 아직 유효한지 반환합니다."""
        return self._vertex_buffer.is_valid and self._index_buffer.is_valid

    @override
    def release(self, device: GPUDevice) -> None:
        """메시가 소유한 정점·인덱스 버퍼를 모두 해제합니다.

        Args:
            device: 해당 메시의 버퍼를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 안전합니다.
            해당 메시를 참조하는 GPU 작업이 완료된 뒤 호출해야 합니다.
        """
        try:
            self._vertex_buffer.release(device)
        finally:
            self._index_buffer.release(device)
