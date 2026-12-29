"""활성 GPU 컴퓨트 패스의 바인딩과 디스패치 기록 기능을 제공합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import wgpu

from .gpu_pass_base import GPUPassBase
from .gpu_shader_binding import COMPUTE_RESOURCE_GROUP, COMPUTE_UNIFORM_GROUP, STORAGE_BINDING_OFFSET

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .gpu_binding_state import GPUBindingState
    from .gpu_buffer import GPUBuffer
    from .gpu_compute_pipeline import GPUComputePipeline


class GPUComputePass(GPUPassBase[wgpu.GPUComputePassEncoder]):
    """컴퓨트 파이프라인, 저장 버퍼, 유니폼을 바인딩하고 디스패치를 기록합니다."""

    def __init__(self, handle: wgpu.GPUComputePassEncoder, bindings: GPUBindingState) -> None:
        """활성 네이티브 컴퓨트 패스 핸들과 바인딩 상태로 초기화합니다.

        Args:
            handle: 활성 wgpu 컴퓨트 패스 인코더
            bindings: 해당 패스에서 사용할 리소스 바인딩 상태
        """
        super().__init__(handle)
        self._bindings: GPUBindingState = bindings

    def bind_pipeline(self, pipeline: GPUComputePipeline) -> None:
        """실행할 컴퓨트 파이프라인을 바인딩합니다.

        Args:
            pipeline: 디스패치에 사용할 컴퓨트 파이프라인

        Raises:
            RuntimeError: 패스가 이미 종료되었거나 파이프라인이 해제된 경우
        """
        self._native_handle.set_pipeline(pipeline._native_pipeline)
        self._bindings.set_layout(pipeline._binding_layout)

    def bind_storage_buffers(self, first_slot: int, buffers: Sequence[GPUBuffer]) -> None:
        """컴퓨트 셰이더에 읽기 전용 저장 버퍼 목록을 바인딩합니다.

        Args:
            first_slot: 바인딩을 시작할 저장 버퍼 슬롯 번호
            buffers: 순서대로 연결할 읽기 전용 저장 버퍼 목록

        Raises:
            ValueError: 슬롯 번호가 음수인 경우
            RuntimeError: 패스가 이미 종료되었거나 버퍼가 해제된 경우
        """
        self._require_active()
        if first_slot < 0:
            raise ValueError("바인딩 슬롯 번호는 0 이상이어야 합니다.")

        for number, buffer in enumerate(buffers, STORAGE_BINDING_OFFSET + first_slot):
            self._bindings.set_resource(COMPUTE_RESOURCE_GROUP, number, buffer._native_buffer)

    def push_uniform_data(self, slot: int, data: bytes) -> None:
        """컴퓨트 셰이더 유니폼 슬롯에 바이트 데이터를 전달합니다.

        Args:
            slot: 컴퓨트 셰이더의 유니폼 버퍼 슬롯 번호
            data: 전달할 직렬화 바이트 데이터

        Raises:
            ValueError: 슬롯 번호가 0~3 범위를 벗어났거나 데이터가 비어 있거나 최대 크기를 넘는 경우
            RuntimeError: 패스가 이미 종료된 경우
        """
        self._require_active()
        self._bindings.push_uniform(COMPUTE_UNIFORM_GROUP, slot, data)

    def dispatch(self, groups_x: int, groups_y: int = 1, groups_z: int = 1) -> None:
        """지정한 그룹 수로 컴퓨트 셰이더를 디스패치합니다.

        Args:
            groups_x: X축 워크그룹 수
            groups_y: Y축 워크그룹 수
            groups_z: Z축 워크그룹 수

        Raises:
            RuntimeError: 패스가 종료되었거나 파이프라인 또는 셰이더가 사용하는 리소스가 바인딩되지 않은 경우
            ValueError: 워크그룹 수 중 하나라도 양수가 아닌 경우
        """
        handle: wgpu.GPUComputePassEncoder = self._native_handle
        if not self._bindings.has_pipeline:
            raise RuntimeError("디스패치 전에 컴퓨트 파이프라인을 바인딩해야 합니다.")

        if groups_x <= 0 or groups_y <= 0 or groups_z <= 0:
            raise ValueError("디스패치 워크그룹 수는 모두 양수여야 합니다.")

        self._bindings.apply(handle)
        handle.dispatch_workgroups(groups_x, groups_y, groups_z)

    @override
    def _end(self) -> None:
        handle: wgpu.GPUComputePassEncoder = self._native_handle
        self._handle = None
        handle.end()
