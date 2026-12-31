"""GPU 장치 생성과 리소스·파이프라인·명령 버퍼·스왑 체인 생성 기능을 제공합니다."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, ClassVar, Final, Self

import wgpu
from wgpu.backends.wgpu_native.extras import set_instance_extras

from ._binding import GPUBindingPool, GPUPipelineBindingLayout
from ._buffers import (
    GPUBuffer,
    GPUBufferOptions,
    GPUBufferUsage,
    GPUIndexElementSize,
    GPUMesh,
    GPUMeshOptions,
    GPUTransferBuffer,
    GPUTransferBufferOptions,
    _align_copy_size,
    _write_native_buffer,
)
from ._commands import GPUCommandBuffer, GPUFence
from ._pipelines import (
    GPUComputePipeline,
    GPUComputePipelineOptions,
    GPUGraphicsPipeline,
    GPUGraphicsPipelineOptions,
    GPUShader,
    GPUShaderOptions,
    GPUShaderStage,
    _build_color_target,
    _build_depth_stencil_state,
    _build_primitive_state,
    _build_vertex_buffers,
)
from ._shader_binding import (
    COMPUTE_BINDING_RULES,
    FRAGMENT_BINDING_RULES,
    VERTEX_BINDING_RULES,
    GPUShaderBinding,
    GPUShaderBindingRules,
    parse_shader_bindings,
)
from ._swap_chain import GPUSwapChain
from ._textures import (
    GPUSampler,
    GPUSamplerOptions,
    GPUTexture,
    GPUTextureFormat,
    GPUTextureOptions,
    GPUTextureType,
    GPUTextureUsage,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...platform import Display


@dataclass(frozen=True, slots=True)
class GPUDeviceOptions:
    """GPU 장치 생성 옵션을 정의합니다."""

    debug_mode: bool = False
    """그래픽스 디버그 검증 계층 활성화 여부."""

    driver_name: str | None = None
    """명시적으로 선택할 wgpu 백엔드 이름(예: D3D12, Vulkan, Metal), 미지정 시 자동 선택."""


_DEFAULT_DEVICE_OPTIONS: Final[GPUDeviceOptions] = GPUDeviceOptions()


class GPUDevice:
    """GPU 장치의 수명과 모든 하위 GPU 리소스 생성을 제공합니다."""

    _FENCE_POLL_INTERVAL: ClassVar[float] = 0.0005
    """여러 펜스 중 하나를 기다릴 때 완료 여부를 확인하는 간격(초)."""

    _ADAPTER_PRIORITIES: ClassVar[dict[str, int]] = {"DiscreteGPU": 0, "IntegratedGPU": 1, "CPU": 3}
    """어댑터 유형별 선택 순위, 낮을수록 우선하며 CPU는 WARP 같은 소프트웨어 렌더러."""

    _UNKNOWN_ADAPTER_PRIORITY: ClassVar[int] = 2
    """유형을 알 수 없는 어댑터의 선택 순위."""

    _OPTIONAL_FEATURES: ClassVar[tuple[str, ...]] = ("polygon-mode-line", "depth32float-stencil8")
    """어댑터가 지원할 때만 활성화할 wgpu 장치 기능 이름."""

    def __init__(self, handle: wgpu.GPUDevice) -> None:
        """이미 생성된 wgpu 장치를 감싸 초기화합니다.

        Args:
            handle: 소유할 wgpu 장치
        """
        self._handle: wgpu.GPUDevice | None = handle
        self._binding_pool: GPUBindingPool = GPUBindingPool(handle)

    @classmethod
    def create(cls, options: GPUDeviceOptions = _DEFAULT_DEVICE_OPTIONS) -> Self:
        """옵션에 맞는 어댑터를 선택해 GPU 장치를 생성합니다.

        Args:
            options: 장치 생성 옵션

        Returns:
            새로 생성한 GPU 장치

        Raises:
            RuntimeError: 조건에 맞는 어댑터가 없거나 장치 생성에 실패한 경우
        """
        try:
            if options.debug_mode:
                cls._enable_debug()

            adapter: wgpu.GPUAdapter = cls._select_adapter(options.driver_name)
            # 장치마다 지원 여부가 다른 기능은 어댑터가 지원할 때만 켭니다.
            features: list[str] = [feature for feature in cls._OPTIONAL_FEATURES if feature in adapter.features]
            return cls(adapter.request_device_sync(required_features=features))
        except RuntimeError as error:
            raise RuntimeError(f"GPU 장치 생성에 실패했습니다. {error}") from error

    @property
    def is_valid(self) -> bool:
        """네이티브 GPU 장치 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @property
    def driver_name(self) -> str:
        """현재 장치가 사용하는 wgpu 백엔드 이름을 반환합니다."""
        return str(self._native_device.adapter_info["backend_type"])

    @property
    def adapter_name(self) -> str:
        """현재 장치가 실행되는 물리 어댑터 이름을 반환합니다."""
        return str(self._native_device.adapter_info["device"])

    def supports_texture_format(
        self,
        texture_format: GPUTextureFormat,
        usage: GPUTextureUsage,
        texture_type: GPUTextureType = GPUTextureType.TEXTURE_2D,
    ) -> bool:
        """지정한 텍스처 형식과 용도 조합이 지원되는지 확인합니다.

        Args:
            texture_format: 지원 여부를 확인할 픽셀 형식
            usage: 사용할 텍스처 용도 플래그
            texture_type: 텍스처 차원 유형

        Returns:
            해당 조합을 현재 장치가 지원하면 True, 아니면 False

        Raises:
            RuntimeError: 장치가 이미 종료된 경우
        """
        # 지원 여부를 직접 조회하는 API가 없어 최소 크기의 텍스처를 만들어 확인합니다.
        native_device: wgpu.GPUDevice = self._native_device
        if texture_format is GPUTextureFormat.INVALID or not usage:
            return False

        attachment: GPUTextureUsage = (
            GPUTextureUsage.COLOR_TARGET if texture_format.is_depth_format else GPUTextureUsage.DEPTH_STENCIL_TARGET
        )
        if usage & attachment:
            return False

        is_cube: bool = texture_type in (GPUTextureType.CUBE, GPUTextureType.CUBE_ARRAY)
        try:
            native_device.create_texture(
                size=(4, 4, 6 if is_cube else 1),
                dimension=texture_type._to_wgpu(),
                format=texture_format._to_wgpu(),
                usage=usage._to_wgpu(),
            ).destroy()
        except wgpu.GPUError:
            return False

        return True

    def create_gpu_buffer(self, options: GPUBufferOptions) -> GPUBuffer:
        """GPU 장치 메모리에 버퍼를 생성합니다.

        Args:
            options: 버퍼 용도와 바이트 크기를 담은 생성 옵션

        Returns:
            생성된 GPU 버퍼

        Raises:
            ValueError: 버퍼 크기가 양수가 아닌 경우
            RuntimeError: 네이티브 버퍼 생성에 실패했거나 장치가 종료된 경우
        """
        if options.size <= 0:
            raise ValueError("GPU 버퍼 크기는 양수여야 합니다.")

        return GPUBuffer(self._create_native_buffer(options.size, options.usage._to_wgpu()), options)

    def create_gpu_transfer_buffer(self, options: GPUTransferBufferOptions) -> GPUTransferBuffer:
        """CPU와 GPU 간 전송에 사용할 전송 버퍼를 생성합니다.

        Args:
            options: 전송 방향과 바이트 크기를 담은 생성 옵션

        Returns:
            생성된 GPU 전송 버퍼

        Raises:
            ValueError: 전송 버퍼 크기가 양수가 아닌 경우
            RuntimeError: 네이티브 전송 버퍼 생성에 실패했거나 장치가 종료된 경우
        """
        if options.size <= 0:
            raise ValueError("GPU 전송 버퍼 크기는 양수여야 합니다.")

        return GPUTransferBuffer(self._create_native_buffer(options.size, options.usage._to_wgpu()), options)

    def create_gpu_texture(self, options: GPUTextureOptions) -> GPUTexture:
        """지정한 유형의 GPU 텍스처를 생성합니다.

        Args:
            options: 유형·크기·픽셀 형식·용도·밉맵·레이어/깊이를 담은 생성 옵션

        Returns:
            생성된 GPU 텍스처

        Raises:
            ValueError: 크기, 밉맵, 레이어/깊이, 형식 또는 유형별 제약이 유효하지 않은 경우
            RuntimeError: 네이티브 텍스처 생성에 실패했거나 장치가 종료된 경우
        """
        if options.width <= 0 or options.height <= 0:
            raise ValueError("GPU 텍스처 너비와 높이는 양수여야 합니다.")

        if options.num_levels <= 0 or options.layer_count_or_depth <= 0:
            raise ValueError("GPU 텍스처 밉맵 레벨 수와 레이어 수(또는 깊이)는 양수여야 합니다.")

        if options.texture_format is GPUTextureFormat.INVALID:
            raise ValueError("유효하지 않은 GPU 텍스처 형식입니다.")

        if options.texture_type is GPUTextureType.TEXTURE_2D and options.layer_count_or_depth != 1:
            raise ValueError("2차원 텍스처의 layer_count_or_depth는 1이어야 합니다.")

        if options.texture_type is GPUTextureType.CUBE and options.layer_count_or_depth != 6:
            raise ValueError("큐브맵 텍스처의 layer_count_or_depth는 6이어야 합니다.")

        if options.texture_type is GPUTextureType.CUBE_ARRAY and options.layer_count_or_depth % 6 != 0:
            raise ValueError("큐브맵 배열 텍스처의 layer_count_or_depth는 6의 배수여야 합니다.")

        native_device: wgpu.GPUDevice = self._native_device
        try:
            handle: wgpu.GPUTexture = native_device.create_texture(
                size=(options.width, options.height, options.layer_count_or_depth),
                mip_level_count=options.num_levels,
                dimension=options.texture_type._to_wgpu(),
                format=options.texture_format._to_wgpu(),
                usage=options.usage._to_wgpu(),
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 텍스처 생성에 실패했습니다. {error}") from error

        return GPUTexture(handle, options)

    def create_gpu_sampler(self, options: GPUSamplerOptions | None = None) -> GPUSampler:
        """텍스처 샘플링에 사용할 GPU 샘플러를 생성합니다.

        Args:
            options: 필터·밉맵·주소 모드를 담은 생성 옵션, 미지정 시 기본값 사용

        Returns:
            생성된 GPU 샘플러

        Raises:
            RuntimeError: 네이티브 샘플러 생성에 실패했거나 장치가 종료된 경우
        """
        resolved: GPUSamplerOptions = options or GPUSamplerOptions()
        try:
            handle: wgpu.GPUSampler = self._native_device.create_sampler(
                min_filter=resolved.min_filter._to_wgpu(),
                mag_filter=resolved.mag_filter._to_wgpu(),
                mipmap_filter=resolved.mipmap_mode._to_wgpu(),
                address_mode_u=resolved.address_mode_u._to_wgpu(),
                address_mode_v=resolved.address_mode_v._to_wgpu(),
                address_mode_w=resolved.address_mode_w._to_wgpu(),
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 샘플러 생성에 실패했습니다. {error}") from error

        return GPUSampler(handle)

    def create_gpu_shader(self, options: GPUShaderOptions) -> GPUShader:
        """WGSL 소스 코드로 그래픽스 셰이더를 생성합니다.

        Args:
            options: 셰이더 소스 코드와 단계, 진입점을 담은 생성 옵션

        Returns:
            생성된 GPU 셰이더

        Raises:
            ValueError: 소스 코드·진입점 이름이 비어 있거나 리소스 선언이 배치 규칙에 맞지 않는 경우
            RuntimeError: 셰이더 컴파일에 실패했거나 장치가 종료된 경우

        Note:
            진입점의 존재 여부와 단계 일치 여부는 파이프라인을 생성할 때 검증됩니다.
        """
        if not options.code.strip():
            raise ValueError("셰이더 소스 코드가 비어 있습니다.")

        if not options.entry_point:
            raise ValueError("셰이더 진입점 이름이 비어 있습니다.")

        rules: GPUShaderBindingRules = (
            VERTEX_BINDING_RULES if options.stage is GPUShaderStage.VERTEX else FRAGMENT_BINDING_RULES
        )
        handle: wgpu.GPUShaderModule = self._create_shader_module(options.code)
        bindings: tuple[GPUShaderBinding, ...] = parse_shader_bindings(options.code, rules, options.entry_point)
        return GPUShader(handle, options.stage, options.entry_point, bindings)

    def create_gpu_graphics_pipeline(self, options: GPUGraphicsPipelineOptions) -> GPUGraphicsPipeline:
        """지정한 상태와 셰이더로 그래픽스 파이프라인을 생성합니다.

        Args:
            options: 셰이더·정점 입력·래스터·깊이·출력 타깃 설명을 담은 생성 옵션

        Returns:
            생성된 그래픽스 파이프라인

        Raises:
            ValueError: 컬러 타깃 설명이 비어 있거나 셰이더 단계·정점 입력·상태 설정이 올바르지 않은 경우
            RuntimeError: 네이티브 파이프라인 생성에 실패했거나 필요한 기능을 장치가 지원하지 않거나 장치가 종료된 경우
        """
        if not options.color_targets:
            raise ValueError("그래픽스 파이프라인에는 하나 이상의 컬러 타깃 설명이 필요합니다.")

        if options.vertex_shader.stage is not GPUShaderStage.VERTEX:
            raise ValueError("정점 셰이더 슬롯에는 VERTEX 단계 셰이더만 지정할 수 있습니다.")

        if options.fragment_shader.stage is not GPUShaderStage.FRAGMENT:
            raise ValueError("프래그먼트 셰이더 슬롯에는 FRAGMENT 단계 셰이더만 지정할 수 있습니다.")

        if options.depth_stencil_format is not None and not options.depth_stencil_format.is_depth_format:
            raise ValueError("깊이·스텐실 타깃에는 깊이 픽셀 형식만 지정할 수 있습니다.")

        native_device: wgpu.GPUDevice = self._native_device
        depth_stencil: wgpu.DepthStencilState | None = None
        if options.depth_stencil_format is not None:
            depth_stencil = _build_depth_stencil_state(
                options.depth_stencil_format, options.depth_stencil_state, options.rasterizer_state
            )

        vertex: wgpu.VertexState = wgpu.VertexState(
            module=options.vertex_shader._native_module,
            entry_point=options.vertex_shader.entry_point,
            buffers=_build_vertex_buffers(options.vertex_buffer_descriptions, options.vertex_attributes),
        )
        fragment: wgpu.FragmentState = wgpu.FragmentState(
            module=options.fragment_shader._native_module,
            entry_point=options.fragment_shader.entry_point,
            targets=[_build_color_target(target) for target in options.color_targets],
        )
        primitive: dict[str, object] = _build_primitive_state(native_device, options)
        try:
            binding_layout: GPUPipelineBindingLayout = self._binding_pool.create_layout(
                (
                    (wgpu.ShaderStage.VERTEX, options.vertex_shader._bindings),
                    (wgpu.ShaderStage.FRAGMENT, options.fragment_shader._bindings),
                )
            )
            handle: wgpu.GPURenderPipeline = native_device.create_render_pipeline(
                layout=binding_layout.handle,
                vertex=vertex,
                primitive=primitive,
                depth_stencil=depth_stencil,
                fragment=fragment,
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 그래픽스 파이프라인 생성에 실패했습니다. {error}") from error

        return GPUGraphicsPipeline(handle, binding_layout)

    def create_gpu_compute_pipeline(self, options: GPUComputePipelineOptions) -> GPUComputePipeline:
        """WGSL 소스 코드로 컴퓨트 파이프라인을 생성합니다.

        Args:
            options: 컴퓨트 셰이더 소스 코드와 진입점을 담은 생성 옵션

        Returns:
            생성된 컴퓨트 파이프라인

        Raises:
            ValueError: 소스 코드·진입점 이름이 비어 있거나 리소스 선언이 배치 규칙에 맞지 않는 경우
            RuntimeError: 셰이더 컴파일 또는 파이프라인 생성에 실패했거나 장치가 종료된 경우
        """
        if not options.code.strip():
            raise ValueError("컴퓨트 셰이더 소스 코드가 비어 있습니다.")

        if not options.entry_point:
            raise ValueError("컴퓨트 셰이더 진입점 이름이 비어 있습니다.")

        native_device: wgpu.GPUDevice = self._native_device
        module: wgpu.GPUShaderModule = self._create_shader_module(options.code)
        bindings: tuple[GPUShaderBinding, ...] = parse_shader_bindings(
            options.code, COMPUTE_BINDING_RULES, options.entry_point
        )
        try:
            binding_layout: GPUPipelineBindingLayout = self._binding_pool.create_layout(
                ((wgpu.ShaderStage.COMPUTE, bindings),)
            )
            handle: wgpu.GPUComputePipeline = native_device.create_compute_pipeline(
                layout=binding_layout.handle,
                compute=wgpu.ProgrammableStage(module=module, entry_point=options.entry_point),
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 컴퓨트 파이프라인 생성에 실패했습니다. {error}") from error

        return GPUComputePipeline(handle, binding_layout)

    def create_gpu_mesh(
        self,
        vertex_data: bytes,
        vertex_stride: int,
        index_data: bytes,
        index_element_size: GPUIndexElementSize = GPUIndexElementSize.UINT32,
    ) -> GPUMesh:
        """원시 정점·인덱스 바이트 데이터를 GPU 버퍼로 업로드해 메시를 생성합니다.

        Args:
            vertex_data: 업로드할 정점 바이트 데이터
            vertex_stride: 정점 하나의 바이트 간격
            index_data: 업로드할 인덱스 바이트 데이터
            index_element_size: 인덱스 원소 크기

        Returns:
            정점·인덱스 버퍼를 소유하는 GPU 메시

        Raises:
            ValueError: 정점 또는 인덱스 데이터가 간격·원소 크기의 양의 배수가 아닌 경우
            RuntimeError: 버퍼 생성 또는 데이터 쓰기에 실패했거나 장치가 종료된 경우

        Note:
            업로드한 데이터는 이후 제출하는 명령 버퍼부터 반영되며, 실패 시 생성한 버퍼를 정리합니다.
        """
        if vertex_stride <= 0 or not vertex_data or len(vertex_data) % vertex_stride != 0:
            raise ValueError("정점 데이터 크기가 정점 간격의 양의 배수가 아닙니다.")

        index_size: int = index_element_size.byte_size
        if not index_data or len(index_data) % index_size != 0:
            raise ValueError("인덱스 데이터 크기가 인덱스 원소 크기의 양의 배수가 아닙니다.")

        vertex_buffer: GPUBuffer = self.create_gpu_buffer(
            GPUBufferOptions(usage=GPUBufferUsage.VERTEX, size=len(vertex_data))
        )
        index_buffer: GPUBuffer | None = None
        try:
            index_buffer = self.create_gpu_buffer(GPUBufferOptions(usage=GPUBufferUsage.INDEX, size=len(index_data)))
            _write_native_buffer(self, vertex_buffer._native_buffer, 0, vertex_data)
            _write_native_buffer(self, index_buffer._native_buffer, 0, index_data)
            return GPUMesh(
                GPUMeshOptions(
                    vertex_buffer=vertex_buffer,
                    vertex_stride=vertex_stride,
                    index_buffer=index_buffer,
                    index_element_size=index_element_size,
                )
            )
        except BaseException:
            vertex_buffer.release(self)
            if index_buffer is not None:
                index_buffer.release(self)

            raise

    def create_gpu_command_buffer(self) -> GPUCommandBuffer:
        """명령 기록과 제출에 사용할 새 GPU 명령 버퍼를 획득합니다.

        Returns:
            새로 획득한 GPU 명령 버퍼

        Raises:
            RuntimeError: 명령 버퍼 획득에 실패했거나 장치가 종료된 경우

        Note:
            GPU 명령 버퍼는 재사용할 수 없으며 한 번 제출하거나 취소해야 합니다.
        """
        native_device: wgpu.GPUDevice = self._native_device
        try:
            encoder: wgpu.GPUCommandEncoder = native_device.create_command_encoder()
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 명령 버퍼 획득에 실패했습니다. {error}") from error

        return GPUCommandBuffer(encoder, native_device.queue, self._binding_pool)

    def create_gpu_swap_chain(self, display: Display) -> GPUSwapChain:
        """지정한 플랫폼 창을 연결해 GPU 스왑 체인을 생성합니다.

        Args:
            display: 렌더링 결과를 표시할 플랫폼 창

        Returns:
            창과 연결된 GPU 스왑 체인

        Raises:
            RuntimeError: 창 연결 또는 출력 형식 설정에 실패했거나 장치가 종료된 경우
        """
        return GPUSwapChain(self, display)

    def wait_for_idle(self) -> None:
        """장치에 제출된 모든 GPU 명령이 완료될 때까지 대기합니다.

        Raises:
            RuntimeError: 대기에 실패했거나 장치가 이미 종료된 경우
        """
        self._native_device.queue.on_submitted_work_done_sync()

    def wait_for_fences(self, fences: Sequence[GPUFence], *, wait_all: bool = True) -> None:
        """지정한 펜스 중 일부 또는 전체가 완료될 때까지 대기합니다.

        Args:
            fences: 완료를 대기할 GPU 펜스 목록
            wait_all: True이면 모든 펜스 완료까지, False이면 하나라도 완료될 때까지 대기

        Raises:
            RuntimeError: 펜스 또는 장치가 이미 해제되었거나 대기에 실패한 경우
        """
        if not fences:
            return

        if wait_all:
            for fence in fences:
                fence.wait(self)

            return

        # 여러 프로미스 중 하나만 기다리는 API가 없어 짧은 간격으로 완료 여부를 확인합니다.
        while not any(fence.is_completed(self) for fence in fences):
            time.sleep(self._FENCE_POLL_INTERVAL)

    def release(self) -> None:
        """네이티브 GPU 장치를 파괴합니다.

        Note:
            장치를 닫기 전에 생성한 모든 리소스와 스왑 체인을 먼저 해제해야 합니다.
        """
        handle: wgpu.GPUDevice | None = self._handle
        if handle is None:
            return

        self._binding_pool.release()
        handle.destroy()
        self._handle = None

    @property
    def _native_device(self) -> wgpu.GPUDevice:
        if self._handle is None:
            raise RuntimeError("GPU 장치가 이미 종료되었습니다.")

        return self._handle

    def _create_native_buffer(self, size: int, usage: int) -> wgpu.GPUBuffer:
        native_device: wgpu.GPUDevice = self._native_device
        try:
            # 정렬되지 않은 크기의 버퍼도 끝까지 복사할 수 있도록 할당 크기를 복사 정렬에 맞춰 올립니다.
            return native_device.create_buffer(size=_align_copy_size(size), usage=usage)
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 버퍼 생성에 실패했습니다. {error}") from error

    def _create_shader_module(self, code: str) -> wgpu.GPUShaderModule:
        try:
            return self._native_device.create_shader_module(code=code)
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 셰이더 생성에 실패했습니다. {error}") from error

    @classmethod
    def _select_adapter(cls, backend_name: str | None) -> wgpu.GPUAdapter:
        adapters: list[wgpu.GPUAdapter] = wgpu.gpu.enumerate_adapters_sync()
        candidates: list[wgpu.GPUAdapter] = [
            adapter for adapter in adapters if backend_name is None or adapter.info["backend_type"] == backend_name
        ]
        if not candidates:
            available: list[str] = sorted({adapter.info["backend_type"] for adapter in adapters})
            raise RuntimeError(f"조건에 맞는 어댑터가 없습니다. 요청: {backend_name or '자동'}, 사용 가능: {available}")

        # 우선순위가 같으면 min이 먼저 나온 항목을 고르므로 wgpu의 백엔드 열거 순서가 유지됩니다.
        return min(candidates, key=cls._get_adapter_priority)

    @classmethod
    def _get_adapter_priority(cls, adapter: wgpu.GPUAdapter) -> int:
        adapter_type: str = adapter.info["adapter_type"]
        return cls._ADAPTER_PRIORITIES.get(adapter_type, cls._UNKNOWN_ADAPTER_PRIORITY)

    @staticmethod
    @cache
    def _enable_debug() -> None:
        # 검증 플래그는 프로세스 전역 wgpu 인스턴스를 만들 때 한 번만 지정할 수 있어 재호출을 캐시로 막습니다.
        set_instance_extras(flags=("Debug", "Validation"))
