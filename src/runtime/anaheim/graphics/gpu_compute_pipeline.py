"""GPU 컴퓨트 파이프라인 상태 객체와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from .gpu_resource import GPUResource

if TYPE_CHECKING:
    import wgpu

    from .gpu_binding_state import GPUPipelineBindingLayout
    from .gpu_device import GPUDevice


@dataclass(frozen=True, slots=True)
class GPUComputePipelineOptions:
    """컴퓨트 파이프라인 생성 옵션을 정의합니다.

    Note:
        읽기 전용 저장 버퍼 슬롯 n은 @group(0) @binding(32 + n)에 선언합니다.
        읽기/쓰기 저장 버퍼 슬롯 n은 @group(1) @binding(n)에, 유니폼 슬롯 n은 @group(2) @binding(n)에 선언합니다.
        선언한 리소스 중 진입점이 사용하는 것만 바인딩하면 됩니다.
        스레드 그룹 크기는 소스의 @workgroup_size로 지정합니다.
    """

    code: str
    """WGSL 컴퓨트 셰이더 소스 코드."""

    entry_point: str = "main"
    """셰이더 진입점 함수 이름."""


class GPUComputePipeline(GPUResource):
    """생성된 GPU 컴퓨트 파이프라인 상태 객체를 관리합니다."""

    def __init__(self, handle: wgpu.GPUComputePipeline, binding_layout: GPUPipelineBindingLayout) -> None:
        """생성된 네이티브 컴퓨트 파이프라인 핸들을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 컴퓨트 파이프라인
            binding_layout: 셰이더가 사용하는 리소스 바인딩 배치
        """
        self._handle: wgpu.GPUComputePipeline | None = handle
        self._binding_layout: GPUPipelineBindingLayout = binding_layout

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 컴퓨트 파이프라인 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 컴퓨트 파이프라인 핸들을 해제합니다.

        Args:
            device: 해당 파이프라인을 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            이미 기록한 명령은 해당 파이프라인을 해제해도 영향을 받지 않습니다.
        """
        # wgpu 파이프라인에는 destroy()가 없어 참조를 놓으면 네이티브 파이프라인이 해제됩니다.
        self._handle = None

    @property
    def _native_pipeline(self) -> wgpu.GPUComputePipeline:
        if self._handle is None:
            raise RuntimeError("GPU 컴퓨트 파이프라인이 이미 해제되었습니다.")

        return self._handle
