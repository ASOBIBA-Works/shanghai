"""정점·인덱스 버퍼와 토폴로지를 묶어 관리하는 GPU 메시를 정의합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gpu_buffer import GPUBuffer
    from .gpu_types import GPUIndexElementSize, GPUPrimitiveTopology


class GPUMesh:
    """그리기에 사용하는 정점·인덱스 버퍼와 프리미티브 조립 정보를 보관합니다."""

    def __init__(
        self,
        vertex_buffer: GPUBuffer,
        vertex_stride: int,
        index_buffer: GPUBuffer,
        index_element_size: GPUIndexElementSize,
        topology: GPUPrimitiveTopology,
    ) -> None:
        """기존 정점·인덱스 버퍼로 GPU 메시를 초기화합니다.

        Args:
            vertex_buffer: 정점 데이터를 보관하는 GPU 버퍼
            vertex_stride: 정점 하나의 바이트 간격
            index_buffer: 인덱스 데이터를 보관하는 GPU 버퍼
            index_element_size: 인덱스 원소 크기
            topology: 정점 조립 방식

        Raises:
            ValueError: 버퍼 크기가 간격 또는 인덱스 크기의 배수가 아닌 경우
        """
        if vertex_stride <= 0 or vertex_buffer.size % vertex_stride != 0:
            raise ValueError("정점 버퍼 크기가 정점 간격의 양의 배수가 아닙니다.")

        element_bytes: int = index_element_size.byte_size
        if index_buffer.size % element_bytes != 0:
            raise ValueError("인덱스 버퍼 크기가 인덱스 원소 크기의 배수가 아닙니다.")

        self._vertex_buffer: GPUBuffer = vertex_buffer
        self._vertex_stride: int = vertex_stride
        self._index_buffer: GPUBuffer = index_buffer
        self._index_element_size: GPUIndexElementSize = index_element_size
        self._topology: GPUPrimitiveTopology = topology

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
    def topology(self) -> GPUPrimitiveTopology:
        """메시의 프리미티브 조립 방식을 반환합니다."""
        return self._topology

    def close(self) -> None:
        """메시가 소유한 정점·인덱스 버퍼를 모두 해제합니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 안전합니다.
            해당 메시를 참조하는 GPU 작업이 완료된 뒤 호출해야 합니다.
        """
        try:
            self._vertex_buffer.close()
        finally:
            self._index_buffer.close()
