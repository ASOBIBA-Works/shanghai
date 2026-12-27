"""정점·인덱스 버퍼를 묶어 관리하는 GPU 메시를 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .gpu_resource import GPUResource

if TYPE_CHECKING:
    from .gpu_buffer import GPUBuffer
    from .gpu_device import GPUDevice
    from .gpu_types import GPUIndexElementSize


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
