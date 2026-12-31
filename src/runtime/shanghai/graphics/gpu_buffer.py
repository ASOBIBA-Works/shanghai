"""GPU 버퍼 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from typing import TYPE_CHECKING, override

import wgpu

from .gpu_resource import GPUResource, _validate_byte_range, _validate_copy_alignment

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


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
