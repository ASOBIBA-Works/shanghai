"""SDL3 GPU 장치와 리소스·파이프라인·명령 버퍼·스왑 체인 생성 기능을 제공합니다."""

from __future__ import annotations

import ctypes
from ctypes import byref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from .._dependencies import SDL
from .._dependencies._sdl3_helpers import _check_sdl_result, _get_sdl_error, _to_int
from .gpu_buffer import GPUBuffer, GPUBufferOptions, GPUBufferUsage
from .gpu_command_buffer import GPUCommandBuffer
from .gpu_compute_pipeline import GPUComputePipeline, GPUComputePipelineOptions
from .gpu_copy_pass import GPUBufferLocation, GPUTransferBufferLocation
from .gpu_fence import GPUFence
from .gpu_graphics_pipeline import GPUGraphicsPipeline, GPUGraphicsPipelineOptions
from .gpu_mesh import GPUMesh, GPUMeshOptions
from .gpu_sampler import GPUSampler, GPUSamplerOptions
from .gpu_shader import GPUShader, GPUShaderOptions, GPUShaderStage
from .gpu_swap_chain import GPUSwapChain
from .gpu_texture import GPUTexture, GPUTextureOptions, GPUTextureType, GPUTextureUsage
from .gpu_transfer_buffer import GPUTransferBuffer, GPUTransferBufferOptions, GPUTransferBufferUsage
from .gpu_types import DEFAULT_SHADER_FORMATS, GPUIndexElementSize, GPUShaderFormat, GPUTextureFormat

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..platform import Display
    from .gpu_graphics_pipeline import (
        GPUColorTargetDescription,
        GPUDepthStencilState,
        GPURasterizerState,
        GPUVertexAttribute,
        GPUVertexBufferDescription,
    )


@dataclass(frozen=True, slots=True)
class GPUDeviceOptions:
    """SDL3 GPU 장치 생성 옵션을 정의합니다."""

    shader_formats: GPUShaderFormat = DEFAULT_SHADER_FORMATS
    """장치가 지원할 셰이더 바이트코드 형식 조합."""

    debug_mode: bool = False
    """그래픽스 디버그 검증 계층 활성화 여부."""

    driver_name: str | None = None
    """명시적으로 선택할 GPU 드라이버 이름, 미지정 시 자동 선택."""


class GPUDevice:
    """SDL3 GPU 장치의 수명과 모든 하위 GPU 리소스 생성을 제공합니다."""

    def __init__(self, handle: SDL.GPUDevice) -> None:
        """이미 생성된 네이티브 SDL3 GPU 장치 핸들을 감싸 초기화합니다.

        Args:
            handle: SDL3 GPU 장치 네이티브 핸들
        """
        self._handle: SDL.GPUDevice | None = handle

    @classmethod
    def create(cls, options: GPUDeviceOptions | None = None) -> Self:
        """지정한 옵션으로 네이티브 SDL3 GPU 장치를 생성하고 래퍼를 반환합니다.

        Args:
            options: GPU 장치 생성 옵션, 미지정 시 기본값 사용

        Returns:
            생성된 SDL3 GPU 장치를 소유하는 래퍼

        Raises:
            RuntimeError: SDL3 GPU 장치 생성에 실패한 경우
        """
        resolved: GPUDeviceOptions = options or GPUDeviceOptions()
        format_flags: int = resolved.shader_formats._to_sdl()
        driver: bytes | None = resolved.driver_name.encode("utf-8") if resolved.driver_name is not None else None
        handle: SDL.GPUDevice | None = SDL.CreateGPUDevice(format_flags, resolved.debug_mode, driver)
        if not handle:
            raise RuntimeError(f"SDL3 GPU 장치 생성에 실패했습니다. {_get_sdl_error()}")

        return cls(handle)

    @property
    def is_valid(self) -> bool:
        """네이티브 GPU 장치 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    @property
    def driver_name(self) -> str:
        """현재 장치가 사용하는 GPU 드라이버 이름을 반환합니다."""
        name: bytes | None = SDL.GetGPUDeviceDriver(self._native_handle)
        return name.decode("utf-8", errors="replace") if name is not None else ""

    @property
    def shader_formats(self) -> GPUShaderFormat:
        """현재 장치가 지원하는 셰이더 바이트코드 형식 조합을 반환합니다."""
        mask: int = _to_int(SDL.GetGPUShaderFormats(self._native_handle))
        return GPUShaderFormat._from_sdl(mask)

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
        return SDL.GPUTextureSupportsFormat(
            self._native_handle,
            texture_format._to_sdl(),
            texture_type._to_sdl(),
            usage._to_sdl(),
        )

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

        info: SDL.GPUBufferCreateInfo = SDL.GPUBufferCreateInfo(
            usage=options.usage._to_sdl(),
            size=options.size,
        )
        handle: SDL.GPUBuffer | None = SDL.CreateGPUBuffer(self._native_handle, byref(info))
        if not handle:
            raise RuntimeError(f"GPU 버퍼 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUBuffer(handle, options)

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

        info: SDL.GPUTransferBufferCreateInfo = SDL.GPUTransferBufferCreateInfo(
            usage=options.usage._to_sdl(),
            size=options.size,
        )
        handle: SDL.GPUTransferBuffer | None = SDL.CreateGPUTransferBuffer(self._native_handle, byref(info))
        if not handle:
            raise RuntimeError(f"GPU 전송 버퍼 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUTransferBuffer(handle, options)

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

        info: SDL.GPUTextureCreateInfo = SDL.GPUTextureCreateInfo(
            type=options.texture_type._to_sdl(),
            format=options.texture_format._to_sdl(),
            usage=options.usage._to_sdl(),
            width=options.width,
            height=options.height,
            layer_count_or_depth=options.layer_count_or_depth,
            num_levels=options.num_levels,
        )
        handle: SDL.GPUTexture | None = SDL.CreateGPUTexture(self._native_handle, byref(info))
        if not handle:
            raise RuntimeError(f"GPU 텍스처 생성에 실패했습니다. {_get_sdl_error()}")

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
        info: SDL.GPUSamplerCreateInfo = SDL.GPUSamplerCreateInfo(
            min_filter=resolved.min_filter._to_sdl(),
            mag_filter=resolved.mag_filter._to_sdl(),
            mipmap_mode=resolved.mipmap_mode._to_sdl(),
            address_mode_u=resolved.address_mode_u._to_sdl(),
            address_mode_v=resolved.address_mode_v._to_sdl(),
            address_mode_w=resolved.address_mode_w._to_sdl(),
        )
        handle: SDL.GPUSampler | None = SDL.CreateGPUSampler(self._native_handle, byref(info))
        if not handle:
            raise RuntimeError(f"GPU 샘플러 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUSampler(handle)

    def create_gpu_shader(self, options: GPUShaderOptions) -> GPUShader:
        """그래픽스 셰이더 바이트코드로 GPU 셰이더를 생성합니다.

        Args:
            options: 셰이더 코드·형식·단계·진입점과 리소스 슬롯 수 옵션

        Returns:
            생성된 GPU 셰이더

        Raises:
            ValueError: 셰이더 바이트코드·진입점이 비어 있거나 리소스 슬롯 수가 음수인 경우
            RuntimeError: 네이티브 셰이더 생성에 실패했거나 장치가 종료된 경우
        """
        if not options.code:
            raise ValueError("셰이더 바이트코드가 비어 있습니다.")

        if not options.entry_point:
            raise ValueError("셰이더 진입점 이름이 비어 있습니다.")

        self._validate_non_negative_counts(
            options.num_samplers,
            options.num_storage_textures,
            options.num_storage_buffers,
            options.num_uniform_buffers,
        )

        native_code: object = (ctypes.c_uint8 * len(options.code)).from_buffer_copy(options.code)
        info: SDL.GPUShaderCreateInfo = SDL.GPUShaderCreateInfo(
            code_size=len(options.code),
            code=native_code,
            entrypoint=options.entry_point.encode("utf-8"),
            format=options.shader_format._to_sdl(),
            stage=options.stage._to_sdl(),
            num_samplers=options.num_samplers,
            num_storage_textures=options.num_storage_textures,
            num_storage_buffers=options.num_storage_buffers,
            num_uniform_buffers=options.num_uniform_buffers,
        )
        handle: SDL.GPUShader | None = SDL.CreateGPUShader(self._native_handle, byref(info))
        if not handle:
            raise RuntimeError(f"GPU 셰이더 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUShader(handle, options.stage)

    def create_gpu_graphics_pipeline(self, options: GPUGraphicsPipelineOptions) -> GPUGraphicsPipeline:
        """지정한 상태와 셰이더로 그래픽스 파이프라인을 생성합니다.

        Args:
            options: 셰이더·정점 입력·래스터·깊이·출력 타깃 설명을 담은 생성 옵션

        Returns:
            생성된 그래픽스 파이프라인

        Raises:
            ValueError: 컬러 타깃 설명이 비어 있거나 셰이더 단계·깊이 형식이 올바르지 않은 경우
            RuntimeError: 네이티브 파이프라인 생성에 실패했거나 장치가 종료된 경우
        """
        if not options.color_targets:
            raise ValueError("그래픽스 파이프라인에는 하나 이상의 컬러 타깃 설명이 필요합니다.")

        if options.vertex_shader.stage is not GPUShaderStage.VERTEX:
            raise ValueError("정점 셰이더 슬롯에는 VERTEX 단계 셰이더만 지정할 수 있습니다.")

        if options.fragment_shader.stage is not GPUShaderStage.FRAGMENT:
            raise ValueError("프래그먼트 셰이더 슬롯에는 FRAGMENT 단계 셰이더만 지정할 수 있습니다.")

        if options.depth_stencil_format is not None and not options.depth_stencil_format.is_depth_format:
            raise ValueError("깊이·스텐실 타깃에는 깊이 픽셀 형식만 지정할 수 있습니다.")

        vertex_input, _buffer_array, _attribute_array = self._build_vertex_input(
            options.vertex_buffer_descriptions, options.vertex_attributes
        )
        target_info, _target_array = self._build_target_info(options.color_targets, options.depth_stencil_format)
        raster: SDL.GPURasterizerState = self._build_rasterizer_state(options.rasterizer_state)
        depth: SDL.GPUDepthStencilState = self._build_depth_stencil_state(options.depth_stencil_state)
        info: SDL.GPUGraphicsPipelineCreateInfo = SDL.GPUGraphicsPipelineCreateInfo(
            vertex_shader=options.vertex_shader._native_handle,
            fragment_shader=options.fragment_shader._native_handle,
            vertex_input_state=vertex_input,
            primitive_type=options.primitive_topology._to_sdl(),
            rasterizer_state=raster,
            depth_stencil_state=depth,
            target_info=target_info,
        )
        handle: SDL.GPUGraphicsPipeline | None = SDL.CreateGPUGraphicsPipeline(self._native_handle, byref(info))
        if not handle:
            raise RuntimeError(f"GPU 그래픽스 파이프라인 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUGraphicsPipeline(handle)

    def create_gpu_compute_pipeline(self, options: GPUComputePipelineOptions) -> GPUComputePipeline:
        """컴퓨트 셰이더 바이트코드와 스레드 그룹 크기로 파이프라인을 생성합니다.

        Args:
            options: 컴퓨트 셰이더 코드·형식·리소스 슬롯 수와 스레드 그룹 크기 옵션

        Returns:
            생성된 컴퓨트 파이프라인

        Raises:
            ValueError: 바이트코드·진입점이 비어 있거나 스레드 그룹 크기·슬롯 수가 올바르지 않은 경우
            RuntimeError: 네이티브 파이프라인 생성에 실패했거나 장치가 종료된 경우
        """
        if not options.code:
            raise ValueError("컴퓨트 셰이더 바이트코드가 비어 있습니다.")

        if not options.entry_point:
            raise ValueError("컴퓨트 셰이더 진입점 이름이 비어 있습니다.")

        if options.threadcount_x <= 0 or options.threadcount_y <= 0 or options.threadcount_z <= 0:
            raise ValueError("컴퓨트 스레드 그룹 크기는 모두 양수여야 합니다.")

        self._validate_non_negative_counts(
            options.num_samplers,
            options.num_readonly_storage_textures,
            options.num_readonly_storage_buffers,
            options.num_readwrite_storage_textures,
            options.num_readwrite_storage_buffers,
            options.num_uniform_buffers,
        )

        native_code: object = (ctypes.c_uint8 * len(options.code)).from_buffer_copy(options.code)
        info: SDL.GPUComputePipelineCreateInfo = SDL.GPUComputePipelineCreateInfo(
            code_size=len(options.code),
            code=native_code,
            entrypoint=options.entry_point.encode("utf-8"),
            format=options.shader_format._to_sdl(),
            num_samplers=options.num_samplers,
            num_readonly_storage_textures=options.num_readonly_storage_textures,
            num_readonly_storage_buffers=options.num_readonly_storage_buffers,
            num_readwrite_storage_textures=options.num_readwrite_storage_textures,
            num_readwrite_storage_buffers=options.num_readwrite_storage_buffers,
            num_uniform_buffers=options.num_uniform_buffers,
            threadcount_x=options.threadcount_x,
            threadcount_y=options.threadcount_y,
            threadcount_z=options.threadcount_z,
        )
        handle: SDL.GPUComputePipeline | None = SDL.CreateGPUComputePipeline(self._native_handle, byref(info))
        if not handle:
            raise RuntimeError(f"GPU 컴퓨트 파이프라인 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUComputePipeline(handle)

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
            RuntimeError: 버퍼 생성·전송 버퍼 매핑·명령 제출에 실패한 경우

        Note:
            내부에서 복사 패스를 즉시 제출하며, 실패 시 생성한 임시·영구 버퍼를 정리합니다.
        """
        if vertex_stride <= 0 or not vertex_data or len(vertex_data) % vertex_stride != 0:
            raise ValueError("정점 데이터 크기가 정점 간격의 양의 배수가 아닙니다.")

        index_size: int = index_element_size.byte_size
        if not index_data or len(index_data) % index_size != 0:
            raise ValueError("인덱스 데이터 크기가 인덱스 원소 크기의 양의 배수가 아닙니다.")

        vertex_buffer: GPUBuffer = self.create_gpu_buffer(
            GPUBufferOptions(usage=GPUBufferUsage.VERTEX, size=len(vertex_data))
        )
        try:
            index_buffer: GPUBuffer = self.create_gpu_buffer(
                GPUBufferOptions(usage=GPUBufferUsage.INDEX, size=len(index_data))
            )
        except BaseException:
            vertex_buffer.release(self)
            raise

        vertex_upload: GPUTransferBuffer | None = None
        index_upload: GPUTransferBuffer | None = None
        try:
            vertex_upload = self.create_gpu_transfer_buffer(
                GPUTransferBufferOptions(usage=GPUTransferBufferUsage.UPLOAD, size=len(vertex_data))
            )
            index_upload = self.create_gpu_transfer_buffer(
                GPUTransferBufferOptions(usage=GPUTransferBufferUsage.UPLOAD, size=len(index_data))
            )
            vertex_upload.write(self, vertex_data)
            index_upload.write(self, index_data)
            command_buffer: GPUCommandBuffer = self.create_gpu_command_buffer()
            try:
                with command_buffer.copy_pass() as copy_pass:
                    copy_pass.upload_buffer(
                        GPUTransferBufferLocation(vertex_upload),
                        GPUBufferLocation(vertex_buffer),
                        len(vertex_data),
                    )
                    copy_pass.upload_buffer(
                        GPUTransferBufferLocation(index_upload),
                        GPUBufferLocation(index_buffer),
                        len(index_data),
                    )

                command_buffer.submit()
            except BaseException:
                if command_buffer.is_valid and not command_buffer.has_active_pass:
                    command_buffer.cancel()

                raise
        except BaseException:
            vertex_buffer.release(self)
            index_buffer.release(self)
            raise
        finally:
            if index_upload is not None:
                index_upload.release(self)
            if vertex_upload is not None:
                vertex_upload.release(self)

        return GPUMesh(
            GPUMeshOptions(
                vertex_buffer=vertex_buffer,
                vertex_stride=vertex_stride,
                index_buffer=index_buffer,
                index_element_size=index_element_size,
            )
        )

    def create_gpu_command_buffer(self) -> GPUCommandBuffer:
        """명령 기록과 제출에 사용할 새 GPU 명령 버퍼를 획득합니다.

        Returns:
            새로 획득한 GPU 명령 버퍼

        Raises:
            RuntimeError: 명령 버퍼 획득에 실패했거나 장치가 종료된 경우

        Note:
            SDL3 GPU 명령 버퍼는 재사용할 수 없으며 한 번 제출하거나 취소해야 합니다.
        """
        handle: SDL.GPUCommandBuffer | None = SDL.AcquireGPUCommandBuffer(self._native_handle)
        if not handle:
            raise RuntimeError(f"GPU 명령 버퍼 획득에 실패했습니다. {_get_sdl_error()}")

        return GPUCommandBuffer(handle)

    def create_gpu_swap_chain(self, display: Display) -> GPUSwapChain:
        """지정한 플랫폼 창을 연결해 GPU 스왑 체인을 생성합니다.

        Args:
            display: 렌더링 결과를 표시할 플랫폼 창

        Returns:
            창과 연결된 GPU 스왑 체인

        Raises:
            RuntimeError: 창 연결, 형식 조회, 깊이 형식 선택에 실패했거나 장치가 종료된 경우
        """
        native_device: SDL.GPUDevice = self._native_handle
        native_window: SDL.Window = display._native_handle
        _check_sdl_result(SDL.ClaimWindowForGPUDevice(native_device, native_window), "GPU 장치에 창 연결")
        try:
            return GPUSwapChain(self, display)
        except BaseException:
            SDL.ReleaseWindowFromGPUDevice(native_device, native_window)
            raise

    def wait_for_idle(self) -> None:
        """장치에 제출된 모든 GPU 명령이 완료될 때까지 대기합니다.

        Raises:
            RuntimeError: 대기에 실패했거나 장치가 이미 종료된 경우
        """
        _check_sdl_result(SDL.WaitForGPUIdle(self._native_handle), "GPU 유휴 대기")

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

        native_fences: list[SDL.GPUFence] = [fence._native_handle for fence in fences]
        fence_array: object = (SDL.GPUFence * len(native_fences))(*native_fences)
        success: bool = SDL.WaitForGPUFences(self._native_handle, wait_all, fence_array, len(native_fences))
        _check_sdl_result(success, "GPU 펜스 대기")

    def release(self) -> None:
        """네이티브 GPU 장치를 파괴합니다.

        Note:
            장치를 닫기 전에 생성한 모든 리소스와 스왑 체인을 먼저 해제해야 합니다.
        """
        handle: SDL.GPUDevice | None = self._handle
        if handle is None:
            return

        SDL.DestroyGPUDevice(handle)
        self._handle = None

    @property
    def _native_handle(self) -> SDL.GPUDevice:
        if self._handle is None:
            raise RuntimeError("GPU 장치가 이미 종료되었습니다.")

        return self._handle

    @staticmethod
    def _validate_non_negative_counts(*counts: int) -> None:
        if any(count < 0 for count in counts):
            raise ValueError("셰이더 리소스 슬롯 수는 0 이상이어야 합니다.")

    @staticmethod
    def _build_vertex_input(
        buffer_descriptions: Sequence[GPUVertexBufferDescription],
        attributes: Sequence[GPUVertexAttribute],
    ) -> tuple[SDL.GPUVertexInputState, object, object]:
        native_buffers: list[SDL.GPUVertexBufferDescription] = [
            SDL.GPUVertexBufferDescription(
                slot=desc.slot,
                pitch=desc.pitch,
                input_rate=desc.input_rate._to_sdl(),
                instance_step_rate=desc.instance_step_rate,
            )
            for desc in buffer_descriptions
        ]
        native_attributes: list[SDL.GPUVertexAttribute] = [
            SDL.GPUVertexAttribute(
                location=attr.location,
                buffer_slot=attr.buffer_slot,
                format=attr.element_format._to_sdl(),
                offset=attr.offset,
            )
            for attr in attributes
        ]
        buffer_array: object = (
            (SDL.GPUVertexBufferDescription * len(native_buffers))(*native_buffers) if native_buffers else None
        )
        attribute_array: object = (
            (SDL.GPUVertexAttribute * len(native_attributes))(*native_attributes) if native_attributes else None
        )
        vertex_input: SDL.GPUVertexInputState = SDL.GPUVertexInputState(
            vertex_buffer_descriptions=buffer_array,
            num_vertex_buffers=len(native_buffers),
            vertex_attributes=attribute_array,
            num_vertex_attributes=len(native_attributes),
        )
        return vertex_input, buffer_array, attribute_array

    @staticmethod
    def _build_target_info(
        color_targets: Sequence[GPUColorTargetDescription],
        depth_stencil_format: GPUTextureFormat | None,
    ) -> tuple[SDL.GPUGraphicsPipelineTargetInfo, object]:
        native_targets: list[SDL.GPUColorTargetDescription] = [
            SDL.GPUColorTargetDescription(
                format=target.texture_format._to_sdl(),
                blend_state=SDL.GPUColorTargetBlendState(
                    src_color_blendfactor=target.blend_state.src_color_blendfactor._to_sdl(),
                    dst_color_blendfactor=target.blend_state.dst_color_blendfactor._to_sdl(),
                    color_blend_op=target.blend_state.color_blend_op._to_sdl(),
                    src_alpha_blendfactor=target.blend_state.src_alpha_blendfactor._to_sdl(),
                    dst_alpha_blendfactor=target.blend_state.dst_alpha_blendfactor._to_sdl(),
                    alpha_blend_op=target.blend_state.alpha_blend_op._to_sdl(),
                    enable_blend=target.blend_state.enable_blend,
                ),
            )
            for target in color_targets
        ]
        target_array: object = (SDL.GPUColorTargetDescription * len(native_targets))(*native_targets)
        depth_format: GPUTextureFormat = (
            depth_stencil_format if depth_stencil_format is not None else GPUTextureFormat.INVALID
        )
        target_info: SDL.GPUGraphicsPipelineTargetInfo = SDL.GPUGraphicsPipelineTargetInfo(
            color_target_descriptions=target_array,
            num_color_targets=len(native_targets),
            depth_stencil_format=depth_format._to_sdl(),
            has_depth_stencil_target=depth_stencil_format is not None,
        )
        return target_info, target_array

    @staticmethod
    def _build_rasterizer_state(state: GPURasterizerState) -> SDL.GPURasterizerState:
        return SDL.GPURasterizerState(
            fill_mode=state.fill_mode._to_sdl(),
            cull_mode=state.cull_mode._to_sdl(),
            front_face=state.front_face._to_sdl(),
            depth_bias_constant_factor=state.depth_bias_constant_factor,
            depth_bias_clamp=state.depth_bias_clamp,
            depth_bias_slope_factor=state.depth_bias_slope_factor,
            enable_depth_bias=state.enable_depth_bias,
            enable_depth_clip=state.enable_depth_clip,
        )

    @staticmethod
    def _build_depth_stencil_state(state: GPUDepthStencilState) -> SDL.GPUDepthStencilState:
        return SDL.GPUDepthStencilState(
            compare_op=state.compare_op._to_sdl(),
            enable_depth_test=state.enable_depth_test,
            enable_depth_write=state.enable_depth_write,
            enable_stencil_test=state.enable_stencil_test,
        )
