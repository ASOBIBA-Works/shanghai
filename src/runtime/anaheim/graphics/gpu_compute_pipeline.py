"""SDL3 GPU 컴퓨트 파이프라인 상태 객체와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_resource import GPUResource
from .gpu_types import GPUShaderFormat

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


@dataclass(frozen=True, slots=True)
class GPUComputePipelineCreateInfo:
    """컴퓨트 파이프라인 생성 정보를 정의합니다."""

    code: bytes
    """컴파일된 컴퓨트 셰이더 바이트코드 또는 소스 바이트열."""

    shader_format: GPUShaderFormat
    """셰이더 바이트코드 형식."""

    threadcount_x: int
    """스레드 그룹 X축 크기."""

    threadcount_y: int = 1
    """스레드 그룹 Y축 크기."""

    threadcount_z: int = 1
    """스레드 그룹 Z축 크기."""

    entry_point: str = "main"
    """셰이더 진입점 함수 이름."""

    num_samplers: int = 0
    """샘플러 슬롯 수."""

    num_readonly_storage_textures: int = 0
    """읽기 전용 저장 텍스처 슬롯 수."""

    num_readonly_storage_buffers: int = 0
    """읽기 전용 저장 버퍼 슬롯 수."""

    num_readwrite_storage_textures: int = 0
    """읽기/쓰기 저장 텍스처 슬롯 수."""

    num_readwrite_storage_buffers: int = 0
    """읽기/쓰기 저장 버퍼 슬롯 수."""

    num_uniform_buffers: int = 0
    """유니폼 버퍼 슬롯 수."""


class GPUComputePipeline(GPUResource):
    """생성된 SDL3 GPU 컴퓨트 파이프라인 상태 객체를 관리합니다."""

    def __init__(self, device: GPUDevice, handle: SDL.GPUComputePipeline) -> None:
        """생성된 네이티브 컴퓨트 파이프라인 핸들을 감싸 초기화합니다.

        Args:
            device: 해당 파이프라인을 소유하는 GPU 장치
            handle: SDL3 GPU 컴퓨트 파이프라인 네이티브 핸들
        """
        super().__init__(device)
        self._handle: SDL.GPUComputePipeline | None = handle

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 컴퓨트 파이프라인 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def close(self) -> None:
        """네이티브 컴퓨트 파이프라인 핸들을 해제합니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            해당 파이프라인을 바인딩한 명령 버퍼가 실행 중이면 완료 후 호출해야 합니다.
        """
        handle: SDL.GPUComputePipeline | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUComputePipeline(self._device._require_open(), handle)
        self._handle = None

    def _require_open(self) -> SDL.GPUComputePipeline:
        if self._handle is None:
            raise RuntimeError("GPU 컴퓨트 파이프라인이 이미 해제되었습니다.")

        return self._handle
