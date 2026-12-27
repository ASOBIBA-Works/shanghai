"""SDL3 GPU 셰이더 리소스와 생성 옵션을 정의합니다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from .gpu_resource import GPUResource
from .gpu_types import GPUShaderFormat

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


class GPUShaderStage(Enum):
    """그래픽스 셰이더 파이프라인 단계를 정의합니다."""

    VERTEX = auto()
    """정점 셰이더 단계를 의미합니다."""

    FRAGMENT = auto()
    """프래그먼트 셰이더 단계를 의미합니다."""

    @classmethod
    def _from_sdl(cls, value: int) -> GPUShaderStage:
        if value == int(SDL.GPU_SHADERSTAGE_VERTEX):
            return cls.VERTEX

        if value == int(SDL.GPU_SHADERSTAGE_FRAGMENT):
            return cls.FRAGMENT

        raise ValueError(f"지원하지 않는 SDL3 셰이더 단계 값입니다: {value}")

    def _to_sdl(self) -> int:
        if self is GPUShaderStage.FRAGMENT:
            return int(SDL.GPU_SHADERSTAGE_FRAGMENT)

        return int(SDL.GPU_SHADERSTAGE_VERTEX)


@dataclass(frozen=True, slots=True)
class GPUShaderOptions:
    """그래픽스 셰이더 생성 옵션을 정의합니다."""

    code: bytes
    """컴파일된 셰이더 바이트코드 또는 소스 바이트열."""

    shader_format: GPUShaderFormat
    """셰이더 바이트코드 형식."""

    stage: GPUShaderStage
    """셰이더 실행 단계."""

    entry_point: str = "main"
    """셰이더 진입점 함수 이름."""

    num_samplers: int = 0
    """셰이더가 참조하는 샘플러 슬롯 수."""

    num_storage_textures: int = 0
    """셰이더가 참조하는 저장 텍스처 슬롯 수."""

    num_storage_buffers: int = 0
    """셰이더가 참조하는 저장 버퍼 슬롯 수."""

    num_uniform_buffers: int = 0
    """셰이더가 참조하는 유니폼 버퍼 슬롯 수."""


class GPUShader(GPUResource):
    """컴파일된 SDL3 GPU 셰이더 핸들의 수명을 관리합니다."""

    def __init__(self, handle: SDL.GPUShader, stage: GPUShaderStage) -> None:
        """생성된 네이티브 셰이더 핸들을 감싸 초기화합니다.

        Args:
            handle: SDL3 GPU 셰이더 네이티브 핸들
            stage: 해당 셰이더의 파이프라인 실행 단계
        """
        self._handle: SDL.GPUShader | None = handle
        self._stage: GPUShaderStage = stage

    @property
    def stage(self) -> GPUShaderStage:
        """해당 셰이더의 파이프라인 단계를 반환합니다."""
        return self._stage

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 셰이더 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @override
    def release(self, device: GPUDevice) -> None:
        """네이티브 GPU 셰이더 핸들을 해제합니다.

        Args:
            device: 해당 셰이더를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
            그래픽스 파이프라인 생성이 끝난 뒤에는 해당 셰이더를 해제해도 파이프라인에 영향을 주지 않습니다.
        """
        handle: SDL.GPUShader | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUShader(device._native_handle, handle)
        self._handle = None

    @property
    def _native_handle(self) -> SDL.GPUShader:
        if self._handle is None:
            raise RuntimeError("GPU 셰이더가 이미 해제되었습니다.")

        return self._handle
