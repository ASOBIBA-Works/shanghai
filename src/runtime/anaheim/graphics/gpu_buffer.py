"""SDL3 GPU 버퍼 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_resource import GPUResource

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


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


@dataclass(frozen=True, slots=True)
class GPUBufferCreateInfo:
    """GPU 버퍼 생성 정보를 정의합니다."""

    usage: GPUBufferUsage
    """버퍼 사용 용도 플래그."""

    size: int
    """생성할 버퍼의 바이트 크기."""


class GPUBuffer(GPUResource):
    """GPU 장치 메모리에 할당된 버퍼의 수명과 속성 조회 기능을 제공합니다."""

    def __init__(self, device: GPUDevice, handle: SDL.GPUBuffer, size: int, usage: GPUBufferUsage) -> None:
        """생성된 네이티브 버퍼 핸들을 감싸 초기화합니다.

        Args:
            device: 해당 버퍼를 소유하는 GPU 장치
            handle: SDL3 GPU 버퍼 네이티브 핸들
            size: 버퍼의 전체 바이트 크기
            usage: 버퍼에 허용된 사용 용도 플래그
        """
        super().__init__(device)
        self._handle: SDL.GPUBuffer | None = handle
        self._size: int = size
        self._usage: GPUBufferUsage = usage

    @property
    def size(self) -> int:
        """버퍼의 전체 바이트 크기를 반환합니다."""
        return self._size

    @property
    def usage(self) -> GPUBufferUsage:
        """버퍼에 지정된 사용 용도 플래그를 반환합니다."""
        return self._usage

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 버퍼 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def close(self) -> None:
        """네이티브 GPU 버퍼 핸들을 해제합니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 버퍼를 참조하는 GPU 작업이 완료된 뒤 호출해야 합니다.
        """
        handle: SDL.GPUBuffer | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUBuffer(self._device._require_open(), handle)
        self._handle = None

    def _require_open(self) -> SDL.GPUBuffer:
        if self._handle is None:
            raise RuntimeError("GPU 버퍼가 이미 해제되었습니다.")

        return self._handle

    def _validate_range(self, offset: int, size: int) -> None:
        if offset < 0 or size <= 0 or offset + size > self._size:
            raise ValueError("버퍼 오프셋 또는 크기가 유효 범위를 벗어났습니다.")


def _to_sdl_buffer_usage(usage: GPUBufferUsage) -> int:
    result: int = 0
    mapping: tuple[tuple[GPUBufferUsage, str], ...] = (
        (GPUBufferUsage.VERTEX, "GPU_BUFFERUSAGE_VERTEX"),
        (GPUBufferUsage.INDEX, "GPU_BUFFERUSAGE_INDEX"),
        (GPUBufferUsage.INDIRECT, "GPU_BUFFERUSAGE_INDIRECT"),
        (GPUBufferUsage.GRAPHICS_STORAGE_READ, "GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ"),
        (GPUBufferUsage.COMPUTE_STORAGE_READ, "GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ"),
        (GPUBufferUsage.COMPUTE_STORAGE_WRITE, "GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE"),
    )
    for flag, symbol in mapping:
        if usage & flag:
            result |= int(getattr(SDL, symbol))

    return result
