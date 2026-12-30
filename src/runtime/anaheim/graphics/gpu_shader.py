"""GPU 셰이더 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, override

from .gpu_resource import GPUResource

if TYPE_CHECKING:
    import wgpu

    from .gpu_device import GPUDevice
    from .gpu_shader_binding import GPUShaderBinding


class GPUShaderStage(Enum):
    """그래픽스 셰이더 파이프라인 단계를 정의합니다."""

    VERTEX = auto()
    """정점 셰이더 단계를 의미합니다."""

    FRAGMENT = auto()
    """프래그먼트 셰이더 단계를 의미합니다."""


@dataclass(frozen=True, slots=True)
class GPUShaderOptions:
    """그래픽스 셰이더 생성 옵션을 정의합니다.

    Note:
        리소스는 정해진 위치에 선언해야 하며, 정점 단계는 그룹 0과 1을, 프래그먼트 단계는 그룹 2와 3을 사용합니다.
        유니폼 슬롯 n은 @group(1 또는 3) @binding(n)에 선언합니다.
        프래그먼트의 텍스처 슬롯 n은 @group(2) @binding(2n)에, 같은 슬롯의 샘플러는 @binding(2n + 1)에 선언합니다.
        읽기 전용 저장 버퍼 슬롯 n은 @group(0 또는 2) @binding(32 + n)에 선언합니다.
        선언한 리소스 중 진입점이 사용하는 것만 바인딩하면 됩니다.
    """

    code: str
    """WGSL 셰이더 소스 코드."""

    stage: GPUShaderStage
    """셰이더 실행 단계."""

    entry_point: str = "main"
    """셰이더 진입점 함수 이름."""


class GPUShader(GPUResource):
    """컴파일된 GPU 셰이더 모듈의 수명을 관리합니다."""

    def __init__(
        self,
        handle: wgpu.GPUShaderModule,
        stage: GPUShaderStage,
        entry_point: str,
        bindings: tuple[GPUShaderBinding, ...] = (),
    ) -> None:
        """생성된 네이티브 셰이더 모듈을 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 셰이더 모듈
            stage: 해당 셰이더의 파이프라인 실행 단계
            entry_point: 파이프라인에서 실행할 진입점 함수 이름
            bindings: 진입점이 사용하는 리소스 바인딩
        """
        self._handle: wgpu.GPUShaderModule | None = handle
        self._stage: GPUShaderStage = stage
        self._entry_point: str = entry_point
        self._bindings: tuple[GPUShaderBinding, ...] = bindings

    @property
    def stage(self) -> GPUShaderStage:
        """해당 셰이더의 파이프라인 단계를 반환합니다."""
        return self._stage

    @property
    def entry_point(self) -> str:
        """해당 셰이더의 진입점 함수 이름을 반환합니다."""
        return self._entry_point

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 셰이더 모듈이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 GPU 셰이더 모듈을 해제합니다.

        Args:
            device: 해당 셰이더를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            그래픽스 파이프라인 생성이 끝난 뒤에는 해당 셰이더를 해제해도 파이프라인에 영향을 주지 않습니다.
        """
        # wgpu 셰이더 모듈에는 destroy()가 없어 참조를 놓으면 네이티브 모듈이 해제됩니다.
        self._handle = None

    @property
    def _native_module(self) -> wgpu.GPUShaderModule:
        if self._handle is None:
            raise RuntimeError("GPU 셰이더가 이미 해제되었습니다.")

        return self._handle
