"""활성 SDL3 GPU 컴퓨트 패스의 바인딩과 디스패치 기록 기능을 제공합니다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_pass_base import GPUPassBase

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .gpu_buffer import GPUBuffer
    from .gpu_command_buffer import GPUCommandBuffer
    from .gpu_compute_pipeline import GPUComputePipeline


@dataclass(frozen=True, slots=True)
class GPUStorageBufferReadWriteBinding:
    """컴퓨트 패스에서 읽고 쓸 저장 버퍼 바인딩을 정의합니다."""

    buffer: GPUBuffer
    """컴퓨트 셰이더에서 읽고 쓸 저장 버퍼."""

    cycle: bool = False
    """기존 리소스가 사용 중일 때 새 내부 버퍼로 순환할지 여부."""


class GPUComputePass(GPUPassBase[SDL.GPUComputePass]):
    """컴퓨트 파이프라인, 저장 버퍼, 유니폼을 바인딩하고 디스패치를 기록합니다."""

    def __init__(self, handle: SDL.GPUComputePass, command_buffer: GPUCommandBuffer) -> None:
        """활성 네이티브 컴퓨트 패스 핸들과 소속 명령 버퍼를 감싸 초기화합니다.

        Args:
            handle: SDL3 GPU 컴퓨트 패스 네이티브 핸들
            command_buffer: 해당 패스를 시작한 명령 버퍼
        """
        super().__init__(handle)
        self._command_buffer: GPUCommandBuffer | None = command_buffer
        self._has_pipeline: bool = False

    def bind_pipeline(self, pipeline: GPUComputePipeline) -> None:
        """실행할 컴퓨트 파이프라인을 바인딩합니다.

        Args:
            pipeline: 디스패치에 사용할 컴퓨트 파이프라인

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 파이프라인이 해제된 경우
        """
        handle: SDL.GPUComputePass = self._native_handle
        SDL.BindGPUComputePipeline(handle, pipeline._native_handle)
        self._has_pipeline = True

    def bind_storage_buffers(self, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        """컴퓨트 셰이더에 읽기 전용 저장 버퍼 목록을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 저장 버퍼 슬롯 번호
            buffers: 순서대로 연결할 읽기 전용 저장 버퍼 목록

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        handle: SDL.GPUComputePass = self._native_handle
        if first_slot < 0:
            raise ValueError("바인딩 슬롯 번호는 0 이상이어야 합니다.")

        if not buffers:
            return

        native_buffers: list[SDL.GPUBuffer] = [buffer._native_handle for buffer in buffers]
        native_array: object = (SDL.GPUBuffer * len(native_buffers))(*native_buffers)
        SDL.BindGPUComputeStorageBuffers(handle, first_slot, native_array, len(native_buffers))

    def push_uniform_data(self, slot: int, data: bytes) -> None:
        """컴퓨트 셰이더 유니폼 슬롯에 바이트 데이터를 전달합니다.

        Args:
            slot: 컴퓨트 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 슬롯 번호가 음수이거나 데이터가 비어 있는 경우
            RuntimeError: 패스 또는 명령 버퍼가 이미 종료된 경우
        """
        command_buffer: GPUCommandBuffer = self._require_command_buffer()
        command_buffer._push_compute_uniform_data(slot, data)

    def dispatch(self, groups_x: int, groups_y: int = 1, groups_z: int = 1) -> None:
        """지정한 그룹 수로 컴퓨트 셰이더를 디스패치합니다.

        Args:
            groups_x: X축 워크그룹 수
            groups_y: Y축 워크그룹 수
            groups_z: Z축 워크그룹 수

        Raises:
            RuntimeError: 패스가 종료되었거나 파이프라인이 바인딩되지 않은 경우
            ValueError: 워크그룹 수 중 하나라도 양수가 아닌 경우
        """
        handle: SDL.GPUComputePass = self._native_handle
        if not self._has_pipeline:
            raise RuntimeError("디스패치 전에 컴퓨트 파이프라인을 바인딩해야 합니다.")

        if groups_x <= 0 or groups_y <= 0 or groups_z <= 0:
            raise ValueError("디스패치 워크그룹 수는 모두 양수여야 합니다.")

        SDL.DispatchGPUCompute(handle, groups_x, groups_y, groups_z)

    @override
    def _end(self) -> None:
        handle: SDL.GPUComputePass = self._native_handle
        self._handle = None
        self._command_buffer = None
        SDL.EndGPUComputePass(handle)

    def _require_command_buffer(self) -> GPUCommandBuffer:
        if self._handle is None or self._command_buffer is None:
            raise RuntimeError("컴퓨트 패스가 이미 종료되었습니다.")

        return self._command_buffer
