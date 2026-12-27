"""SDL3 GPU 장치와 리소스·파이프라인·명령 버퍼·스왑 체인 생성 기능을 제공합니다."""

from __future__ import annotations

import ctypes
from ctypes import byref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from .._dependencies import SDL
from ..platform.display import _check_sdl_result, _get_sdl_error, _to_int
from .gpu_buffer import GPUBuffer, GPUBufferCreateInfo, GPUBufferUsage, _to_sdl_buffer_usage
from .gpu_command_buffer import GPUCommandBuffer
from .gpu_compute_pipeline import GPUComputePipeline, GPUComputePipelineCreateInfo
from .gpu_fence import GPUFence
from .gpu_graphics_pipeline import GPUGraphicsPipeline, GPUGraphicsPipelineCreateInfo
from .gpu_mesh import GPUMesh
from .gpu_sampler import GPUSampler, GPUSamplerCreateInfo
from .gpu_shader import GPUShader, GPUShaderCreateInfo, _to_sdl_shader_stage
from .gpu_swap_chain import GPUSwapChain
from .gpu_texture import (
    GPUTexture2D,
    GPUTexture2DCreateInfo,
    GPUTextureType,
    GPUTextureUsage,
    _to_sdl_texture_type,
    _to_sdl_texture_usage,
)
from .gpu_transfer_buffer import (
    GPUTransferBuffer,
    GPUTransferBufferCreateInfo,
    GPUTransferBufferUsage,
    _to_sdl_transfer_buffer_usage,
)
from .gpu_types import (
    DEFAULT_SHADER_FORMATS,
    GPUIndexElementSize,
    GPUPrimitiveTopology,
    GPUShaderFormat,
    GPUTextureFormat,
    _from_sdl_shader_format,
    _from_sdl_texture_format,
    _to_sdl_address_mode,
    _to_sdl_blend_factor,
    _to_sdl_blend_op,
    _to_sdl_compare_op,
    _to_sdl_cull_mode,
    _to_sdl_fill_mode,
    _to_sdl_filter,
    _to_sdl_front_face,
    _to_sdl_mipmap_mode,
    _to_sdl_primitive_topology,
    _to_sdl_shader_format,
    _to_sdl_texture_format,
    _to_sdl_vertex_format,
    _to_sdl_vertex_input_rate,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..platform import Display
    from .gpu_copy_pass import GPUCopyPass


_DEPTH_FORMAT_CANDIDATES: tuple[GPUTextureFormat, ...] = (
    GPUTextureFormat.D32_FLOAT,
    GPUTextureFormat.D24_UNORM,
    GPUTextureFormat.D16_UNORM,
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
        format_flags: int = _to_sdl_shader_format(resolved.shader_formats)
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
        name: bytes | None = SDL.GetGPUDeviceDriver(self._require_open())
        return name.decode("utf-8", errors="replace") if name is not None else ""

    @property
    def shader_formats(self) -> GPUShaderFormat:
        """현재 장치가 지원하는 셰이더 바이트코드 형식 조합을 반환합니다."""
        mask: int = _to_int(SDL.GetGPUShaderFormats(self._require_open()))
        return _from_sdl_shader_format(mask)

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
            self._require_open(),
            _to_sdl_texture_format(texture_format),
            _to_sdl_texture_type(texture_type),
            _to_sdl_texture_usage(usage),
        )

    def create_buffer(self, create_info: GPUBufferCreateInfo) -> GPUBuffer:
        """GPU 장치 메모리에 버퍼를 생성합니다.

        Args:
            create_info: 버퍼 용도와 바이트 크기를 담은 생성 정보

        Returns:
            생성된 GPU 버퍼

        Raises:
            ValueError: 버퍼 크기가 양수가 아닌 경우
            RuntimeError: 네이티브 버퍼 생성에 실패했거나 장치가 종료된 경우
        """
        if create_info.size <= 0:
            raise ValueError("GPU 버퍼 크기는 양수여야 합니다.")

        info: SDL.GPUBufferCreateInfo = SDL.GPUBufferCreateInfo(
            usage=_to_sdl_buffer_usage(create_info.usage),
            size=create_info.size,
        )
        handle: SDL.GPUBuffer | None = SDL.CreateGPUBuffer(self._require_open(), byref(info))
        if not handle:
            raise RuntimeError(f"GPU 버퍼 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUBuffer(self, handle, create_info.size, create_info.usage)

    def create_transfer_buffer(self, create_info: GPUTransferBufferCreateInfo) -> GPUTransferBuffer:
        """CPU와 GPU 간 전송에 사용할 전송 버퍼를 생성합니다.

        Args:
            create_info: 전송 방향과 바이트 크기를 담은 생성 정보

        Returns:
            생성된 GPU 전송 버퍼

        Raises:
            ValueError: 전송 버퍼 크기가 양수가 아닌 경우
            RuntimeError: 네이티브 전송 버퍼 생성에 실패했거나 장치가 종료된 경우
        """
        if create_info.size <= 0:
            raise ValueError("GPU 전송 버퍼 크기는 양수여야 합니다.")

        info: SDL.GPUTransferBufferCreateInfo = SDL.GPUTransferBufferCreateInfo(
            usage=_to_sdl_transfer_buffer_usage(create_info.usage),
            size=create_info.size,
        )
        handle: SDL.GPUTransferBuffer | None = SDL.CreateGPUTransferBuffer(self._require_open(), byref(info))
        if not handle:
            raise RuntimeError(f"GPU 전송 버퍼 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUTransferBuffer(self, handle, create_info.size, create_info.usage)

    def create_texture_2d(self, create_info: GPUTexture2DCreateInfo) -> GPUTexture2D:
        """2차원 GPU 텍스처를 생성합니다.

        Args:
            create_info: 크기·픽셀 형식·용도·밉맵·레이어 수를 담은 생성 정보

        Returns:
            생성된 2차원 GPU 텍스처

        Raises:
            ValueError: 크기, 밉맵 레벨 수, 레이어 수 중 하나라도 양수가 아닌 경우
            RuntimeError: 네이티브 텍스처 생성에 실패했거나 장치가 종료된 경우
        """
        if create_info.width <= 0 or create_info.height <= 0:
            raise ValueError("GPU 텍스처 너비와 높이는 양수여야 합니다.")

        if create_info.num_levels <= 0 or create_info.layer_count <= 0:
            raise ValueError("GPU 텍스처 밉맵 레벨 수와 레이어 수는 양수여야 합니다.")

        info: SDL.GPUTextureCreateInfo = SDL.GPUTextureCreateInfo(
            type=_to_sdl_texture_type(GPUTextureType.TEXTURE_2D),
            format=_to_sdl_texture_format(create_info.texture_format),
            usage=_to_sdl_texture_usage(create_info.usage),
            width=create_info.width,
            height=create_info.height,
            layer_count_or_depth=create_info.layer_count,
            num_levels=create_info.num_levels,
        )
        handle: SDL.GPUTexture | None = SDL.CreateGPUTexture(self._require_open(), byref(info))
        if not handle:
            raise RuntimeError(f"GPU 텍스처 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUTexture2D(
            self,
            handle,
            create_info.width,
            create_info.height,
            create_info.texture_format,
            create_info.usage,
            num_levels=create_info.num_levels,
            layer_count=create_info.layer_count,
        )

    def create_sampler(self, create_info: GPUSamplerCreateInfo | None = None) -> GPUSampler:
        """텍스처 샘플링에 사용할 GPU 샘플러를 생성합니다.

        Args:
            create_info: 필터·밉맵·주소 모드를 담은 생성 정보, 미지정 시 기본값 사용

        Returns:
            생성된 GPU 샘플러

        Raises:
            RuntimeError: 네이티브 샘플러 생성에 실패했거나 장치가 종료된 경우
        """
        resolved: GPUSamplerCreateInfo = create_info or GPUSamplerCreateInfo()
        info: SDL.GPUSamplerCreateInfo = SDL.GPUSamplerCreateInfo(
            min_filter=_to_sdl_filter(resolved.min_filter),
            mag_filter=_to_sdl_filter(resolved.mag_filter),
            mipmap_mode=_to_sdl_mipmap_mode(resolved.mipmap_mode),
            address_mode_u=_to_sdl_address_mode(resolved.address_mode_u),
            address_mode_v=_to_sdl_address_mode(resolved.address_mode_v),
            address_mode_w=_to_sdl_address_mode(resolved.address_mode_w),
        )
        handle: SDL.GPUSampler | None = SDL.CreateGPUSampler(self._require_open(), byref(info))
        if not handle:
            raise RuntimeError(f"GPU 샘플러 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUSampler(self, handle)

    def create_shader(self, create_info: GPUShaderCreateInfo) -> GPUShader:
        """그래픽스 셰이더 바이트코드로 GPU 셰이더를 생성합니다.

        Args:
            create_info: 셰이더 코드·형식·단계·진입점과 리소스 슬롯 수 정보

        Returns:
            생성된 GPU 셰이더

        Raises:
            ValueError: 셰이더 바이트코드가 비어 있는 경우
            RuntimeError: 네이티브 셰이더 생성에 실패했거나 장치가 종료된 경우
        """
        if not create_info.code:
            raise ValueError("셰이더 바이트코드가 비어 있습니다.")

        native_code: object = (ctypes.c_uint8 * len(create_info.code)).from_buffer_copy(create_info.code)
        info: SDL.GPUShaderCreateInfo = SDL.GPUShaderCreateInfo(
            code_size=len(create_info.code),
            code=native_code,
            entrypoint=create_info.entry_point.encode("utf-8"),
            format=_to_sdl_shader_format(create_info.shader_format),
            stage=_to_sdl_shader_stage(create_info.stage),
            num_samplers=create_info.num_samplers,
            num_storage_textures=create_info.num_storage_textures,
            num_storage_buffers=create_info.num_storage_buffers,
            num_uniform_buffers=create_info.num_uniform_buffers,
        )
        handle: SDL.GPUShader | None = SDL.CreateGPUShader(self._require_open(), byref(info))
        if not handle:
            raise RuntimeError(f"GPU 셰이더 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUShader(self, handle, create_info.stage)

    def create_graphics_pipeline(self, create_info: GPUGraphicsPipelineCreateInfo) -> GPUGraphicsPipeline:
        """지정한 상태와 셰이더로 그래픽스 파이프라인을 생성합니다.

        Args:
            create_info: 셰이더·정점 입력·래스터·깊이·출력 타깃 설명을 담은 생성 정보

        Returns:
            생성된 그래픽스 파이프라인

        Raises:
            ValueError: 컬러 타깃 설명이 비어 있는 경우
            RuntimeError: 네이티브 파이프라인 생성에 실패했거나 장치가 종료된 경우
        """
        if not create_info.color_targets:
            raise ValueError("그래픽스 파이프라인에는 하나 이상의 컬러 타깃 설명이 필요합니다.")

        native_buffers: list[SDL.GPUVertexBufferDescription] = [
            SDL.GPUVertexBufferDescription(
                slot=desc.slot,
                pitch=desc.pitch,
                input_rate=_to_sdl_vertex_input_rate(desc.input_rate),
                instance_step_rate=desc.instance_step_rate,
            )
            for desc in create_info.vertex_buffer_descriptions
        ]
        native_attributes: list[SDL.GPUVertexAttribute] = [
            SDL.GPUVertexAttribute(
                location=attr.location,
                buffer_slot=attr.buffer_slot,
                format=_to_sdl_vertex_format(attr.element_format),
                offset=attr.offset,
            )
            for attr in create_info.vertex_attributes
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

        native_targets: list[SDL.GPUColorTargetDescription] = [
            SDL.GPUColorTargetDescription(
                format=_to_sdl_texture_format(target.texture_format),
                blend_state=SDL.GPUColorTargetBlendState(
                    src_color_blendfactor=_to_sdl_blend_factor(target.blend_state.src_color_blendfactor),
                    dst_color_blendfactor=_to_sdl_blend_factor(target.blend_state.dst_color_blendfactor),
                    color_blend_op=_to_sdl_blend_op(target.blend_state.color_blend_op),
                    src_alpha_blendfactor=_to_sdl_blend_factor(target.blend_state.src_alpha_blendfactor),
                    dst_alpha_blendfactor=_to_sdl_blend_factor(target.blend_state.dst_alpha_blendfactor),
                    alpha_blend_op=_to_sdl_blend_op(target.blend_state.alpha_blend_op),
                    enable_blend=target.blend_state.enable_blend,
                ),
            )
            for target in create_info.color_targets
        ]
        target_array: object = (SDL.GPUColorTargetDescription * len(native_targets))(*native_targets)
        has_depth: bool = create_info.depth_stencil_format is not None
        depth_format: GPUTextureFormat = (
            create_info.depth_stencil_format
            if create_info.depth_stencil_format is not None
            else GPUTextureFormat.INVALID
        )
        target_info: SDL.GPUGraphicsPipelineTargetInfo = SDL.GPUGraphicsPipelineTargetInfo(
            color_target_descriptions=target_array,
            num_color_targets=len(native_targets),
            depth_stencil_format=_to_sdl_texture_format(depth_format),
            has_depth_stencil_target=has_depth,
        )

        raster: SDL.GPURasterizerState = SDL.GPURasterizerState(
            fill_mode=_to_sdl_fill_mode(create_info.rasterizer_state.fill_mode),
            cull_mode=_to_sdl_cull_mode(create_info.rasterizer_state.cull_mode),
            front_face=_to_sdl_front_face(create_info.rasterizer_state.front_face),
            depth_bias_constant_factor=create_info.rasterizer_state.depth_bias_constant_factor,
            depth_bias_clamp=create_info.rasterizer_state.depth_bias_clamp,
            depth_bias_slope_factor=create_info.rasterizer_state.depth_bias_slope_factor,
            enable_depth_bias=create_info.rasterizer_state.enable_depth_bias,
            enable_depth_clip=create_info.rasterizer_state.enable_depth_clip,
        )
        depth: SDL.GPUDepthStencilState = SDL.GPUDepthStencilState(
            compare_op=_to_sdl_compare_op(create_info.depth_stencil_state.compare_op),
            enable_depth_test=create_info.depth_stencil_state.enable_depth_test,
            enable_depth_write=create_info.depth_stencil_state.enable_depth_write,
            enable_stencil_test=create_info.depth_stencil_state.enable_stencil_test,
        )
        info: SDL.GPUGraphicsPipelineCreateInfo = SDL.GPUGraphicsPipelineCreateInfo(
            vertex_shader=create_info.vertex_shader._require_open(),
            fragment_shader=create_info.fragment_shader._require_open(),
            vertex_input_state=vertex_input,
            primitive_type=_to_sdl_primitive_topology(create_info.primitive_topology),
            rasterizer_state=raster,
            depth_stencil_state=depth,
            target_info=target_info,
        )
        handle: SDL.GPUGraphicsPipeline | None = SDL.CreateGPUGraphicsPipeline(self._require_open(), byref(info))
        if not handle:
            raise RuntimeError(f"GPU 그래픽스 파이프라인 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUGraphicsPipeline(self, handle)

    def create_compute_pipeline(self, create_info: GPUComputePipelineCreateInfo) -> GPUComputePipeline:
        """컴퓨트 셰이더 바이트코드와 스레드 그룹 크기로 파이프라인을 생성합니다.

        Args:
            create_info: 컴퓨트 셰이더 코드·형식·리소스 슬롯 수와 스레드 그룹 크기 정보

        Returns:
            생성된 컴퓨트 파이프라인

        Raises:
            ValueError: 바이트코드가 비어 있거나 스레드 그룹 크기가 양수가 아닌 경우
            RuntimeError: 네이티브 파이프라인 생성에 실패했거나 장치가 종료된 경우
        """
        if not create_info.code:
            raise ValueError("컴퓨트 셰이더 바이트코드가 비어 있습니다.")

        if create_info.threadcount_x <= 0 or create_info.threadcount_y <= 0 or create_info.threadcount_z <= 0:
            raise ValueError("컴퓨트 스레드 그룹 크기는 모두 양수여야 합니다.")

        native_code: object = (ctypes.c_uint8 * len(create_info.code)).from_buffer_copy(create_info.code)
        info: SDL.GPUComputePipelineCreateInfo = SDL.GPUComputePipelineCreateInfo(
            code_size=len(create_info.code),
            code=native_code,
            entrypoint=create_info.entry_point.encode("utf-8"),
            format=_to_sdl_shader_format(create_info.shader_format),
            num_samplers=create_info.num_samplers,
            num_readonly_storage_textures=create_info.num_readonly_storage_textures,
            num_readonly_storage_buffers=create_info.num_readonly_storage_buffers,
            num_readwrite_storage_textures=create_info.num_readwrite_storage_textures,
            num_readwrite_storage_buffers=create_info.num_readwrite_storage_buffers,
            num_uniform_buffers=create_info.num_uniform_buffers,
            threadcount_x=create_info.threadcount_x,
            threadcount_y=create_info.threadcount_y,
            threadcount_z=create_info.threadcount_z,
        )
        handle: SDL.GPUComputePipeline | None = SDL.CreateGPUComputePipeline(self._require_open(), byref(info))
        if not handle:
            raise RuntimeError(f"GPU 컴퓨트 파이프라인 생성에 실패했습니다. {_get_sdl_error()}")

        return GPUComputePipeline(self, handle)

    def create_mesh(
        self,
        vertex_data: bytes,
        vertex_stride: int,
        index_data: bytes,
        index_element_size: GPUIndexElementSize = GPUIndexElementSize.UINT32,
        topology: GPUPrimitiveTopology = GPUPrimitiveTopology.TRIANGLE_LIST,
    ) -> GPUMesh:
        """원시 정점·인덱스 바이트 데이터를 GPU 버퍼로 업로드해 메시를 생성합니다.

        Args:
            vertex_data: 업로드할 정점 바이트 데이터
            vertex_stride: 정점 하나의 바이트 간격
            index_data: 업로드할 인덱스 바이트 데이터
            index_element_size: 인덱스 원소 크기
            topology: 정점 조립 방식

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

        vertex_buffer: GPUBuffer = self.create_buffer(
            GPUBufferCreateInfo(usage=GPUBufferUsage.VERTEX, size=len(vertex_data))
        )
        try:
            index_buffer: GPUBuffer = self.create_buffer(
                GPUBufferCreateInfo(usage=GPUBufferUsage.INDEX, size=len(index_data))
            )
        except BaseException:
            vertex_buffer.close()
            raise

        vertex_upload: GPUTransferBuffer | None = None
        index_upload: GPUTransferBuffer | None = None
        try:
            vertex_upload = self.create_transfer_buffer(
                GPUTransferBufferCreateInfo(usage=GPUTransferBufferUsage.UPLOAD, size=len(vertex_data))
            )
            index_upload = self.create_transfer_buffer(
                GPUTransferBufferCreateInfo(usage=GPUTransferBufferUsage.UPLOAD, size=len(index_data))
            )
            vertex_upload.write(vertex_data)
            index_upload.write(index_data)
            command_buffer: GPUCommandBuffer = self.create_command_buffer()
            try:
                copy_pass: GPUCopyPass = command_buffer.begin_copy_pass()
                try:
                    copy_pass.upload_buffer(vertex_upload, vertex_buffer, len(vertex_data))
                    copy_pass.upload_buffer(index_upload, index_buffer, len(index_data))
                finally:
                    command_buffer.end_pass(copy_pass)

                command_buffer.submit()
            except BaseException:
                if command_buffer.is_valid and not command_buffer.has_active_pass:
                    command_buffer.cancel()

                raise
        except BaseException:
            vertex_buffer.close()
            index_buffer.close()
            raise
        finally:
            if index_upload is not None:
                index_upload.close()
            if vertex_upload is not None:
                vertex_upload.close()

        return GPUMesh(
            vertex_buffer,
            vertex_stride,
            index_buffer,
            index_element_size,
            topology,
        )

    def create_command_buffer(self) -> GPUCommandBuffer:
        """명령 기록과 제출에 사용할 새 GPU 명령 버퍼를 획득합니다.

        Returns:
            새로 획득한 GPU 명령 버퍼

        Raises:
            RuntimeError: 명령 버퍼 획득에 실패했거나 장치가 종료된 경우

        Note:
            SDL3 GPU 명령 버퍼는 재사용할 수 없으며 한 번 제출하거나 취소해야 합니다.
        """
        handle: SDL.GPUCommandBuffer | None = SDL.AcquireGPUCommandBuffer(self._require_open())
        if not handle:
            raise RuntimeError(f"GPU 명령 버퍼 획득에 실패했습니다. {_get_sdl_error()}")

        return GPUCommandBuffer(self, handle)

    def create_swap_chain(self, display: Display, *, use_depth: bool = True) -> GPUSwapChain:
        """지정한 플랫폼 창을 연결해 GPU 스왑 체인을 생성합니다.

        Args:
            display: 렌더링 결과를 표시할 플랫폼 창
            use_depth: 창 크기에 맞춘 깊이 텍스처를 자동 관리할지 여부

        Returns:
            창과 연결된 GPU 스왑 체인

        Raises:
            RuntimeError: 창 연결, 형식 조회, 깊이 형식 선택에 실패했거나 장치가 종료된 경우
        """
        native_device: SDL.GPUDevice = self._require_open()
        native_window: SDL.Window = display._native_handle
        _check_sdl_result(SDL.ClaimWindowForGPUDevice(native_device, native_window), "GPU 장치에 창 연결")

        raw_format: int = _to_int(SDL.GetGPUSwapchainTextureFormat(native_device, native_window))
        color_format: GPUTextureFormat = _from_sdl_texture_format(raw_format)
        if color_format is GPUTextureFormat.INVALID:
            SDL.ReleaseWindowFromGPUDevice(native_device, native_window)
            raise RuntimeError("스왑 체인의 컬러 픽셀 형식을 확인하지 못했습니다.")

        depth_format: GPUTextureFormat | None = None
        if use_depth:
            for candidate in _DEPTH_FORMAT_CANDIDATES:
                if self.supports_texture_format(candidate, GPUTextureUsage.DEPTH_STENCIL_TARGET):
                    depth_format = candidate
                    break

            if depth_format is None:
                SDL.ReleaseWindowFromGPUDevice(native_device, native_window)
                raise RuntimeError("GPU 장치에서 사용 가능한 깊이 텍스처 형식을 찾지 못했습니다.")

        return GPUSwapChain(
            self,
            display,
            native_window,
            color_format,
            depth_format=depth_format,
        )

    def wait_for_idle(self) -> None:
        """장치에 제출된 모든 GPU 명령이 완료될 때까지 대기합니다.

        Raises:
            RuntimeError: 대기에 실패했거나 장치가 이미 종료된 경우
        """
        _check_sdl_result(SDL.WaitForGPUIdle(self._require_open()), "GPU 유휴 대기")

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

        native_fences: list[SDL.GPUFence] = [fence._require_open() for fence in fences]
        fence_array: object = (SDL.GPUFence * len(native_fences))(*native_fences)
        success: bool = SDL.WaitForGPUFences(self._require_open(), wait_all, fence_array, len(native_fences))
        _check_sdl_result(success, "GPU 펜스 대기")

    def close(self) -> None:
        """네이티브 GPU 장치를 파괴합니다.

        Note:
            장치를 닫기 전에 생성한 모든 리소스와 스왑 체인을 먼저 해제해야 합니다.
        """
        handle: SDL.GPUDevice | None = self._handle
        if handle is None:
            return

        SDL.DestroyGPUDevice(handle)
        self._handle = None

    def _require_open(self) -> SDL.GPUDevice:
        if self._handle is None:
            raise RuntimeError("GPU 장치가 이미 종료되었습니다.")

        return self._handle
