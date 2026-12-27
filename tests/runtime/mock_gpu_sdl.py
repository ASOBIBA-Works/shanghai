"""graphics 단위 테스트에서 공유하는 모의 SDL3 GPU 바인딩을 제공합니다."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

from anaheim._dependencies import _sdl3_helpers as sdl3_helpers_module
from anaheim.graphics import (
    gpu_buffer,
    gpu_command_buffer,
    gpu_compute_pass,
    gpu_device,
    gpu_fence,
    gpu_graphics_pipeline,
    gpu_render_pass,
    gpu_resource,
    gpu_sampler,
    gpu_shader,
    gpu_swap_chain,
    gpu_texture,
    gpu_transfer_buffer,
    gpu_types,
)
from anaheim.graphics import gpu_compute_pipeline as gpu_compute_pipeline_module
from anaheim.graphics import gpu_copy_pass as gpu_copy_pass_module


def _struct(name: str, fields: list[tuple[str, Any]]) -> type[ctypes.Structure]:
    return type(name, (ctypes.Structure,), {"_fields_": fields})


class MockFColor(ctypes.Structure):
    """모의 SDL_FColor 구조체."""

    _fields_ = [("r", ctypes.c_float), ("g", ctypes.c_float), ("b", ctypes.c_float), ("a", ctypes.c_float)]


class MockRect(ctypes.Structure):
    """모의 SDL_Rect 구조체."""

    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32), ("w", ctypes.c_int32), ("h", ctypes.c_int32)]


class MockGPUSDL:
    """graphics 모듈 단위 테스트용 모의 SDL3 GPU 바인딩."""

    # Shader formats
    GPU_SHADERFORMAT_INVALID: int = 0
    GPU_SHADERFORMAT_PRIVATE: int = 1 << 0
    GPU_SHADERFORMAT_SPIRV: int = 1 << 1
    GPU_SHADERFORMAT_DXBC: int = 1 << 2
    GPU_SHADERFORMAT_DXIL: int = 1 << 3
    GPU_SHADERFORMAT_MSL: int = 1 << 4
    GPU_SHADERFORMAT_METALLIB: int = 1 << 5

    # Shader stages
    GPU_SHADERSTAGE_VERTEX: int = 0
    GPU_SHADERSTAGE_FRAGMENT: int = 1

    # Buffer usage
    GPU_BUFFERUSAGE_VERTEX: int = 1 << 0
    GPU_BUFFERUSAGE_INDEX: int = 1 << 1
    GPU_BUFFERUSAGE_INDIRECT: int = 1 << 2
    GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ: int = 1 << 3
    GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ: int = 1 << 4
    GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE: int = 1 << 5

    # Transfer buffer usage
    GPU_TRANSFERBUFFERUSAGE_UPLOAD: int = 0
    GPU_TRANSFERBUFFERUSAGE_DOWNLOAD: int = 1

    # Texture types / formats / usage
    GPU_TEXTURETYPE_2D: int = 0
    GPU_TEXTURETYPE_2D_ARRAY: int = 1
    GPU_TEXTURETYPE_3D: int = 2
    GPU_TEXTURETYPE_CUBE: int = 3
    GPU_TEXTURETYPE_CUBE_ARRAY: int = 4
    GPU_TEXTUREFORMAT_INVALID: int = 0
    GPU_TEXTUREFORMAT_R8G8B8A8_UNORM: int = 1
    GPU_TEXTUREFORMAT_B8G8R8A8_UNORM: int = 2
    GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB: int = 3
    GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB: int = 4
    GPU_TEXTUREFORMAT_D16_UNORM: int = 5
    GPU_TEXTUREFORMAT_D24_UNORM: int = 6
    GPU_TEXTUREFORMAT_D32_FLOAT: int = 7
    GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT: int = 8
    GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT: int = 9

    GPU_TEXTUREUSAGE_SAMPLER: int = 1 << 0
    GPU_TEXTUREUSAGE_COLOR_TARGET: int = 1 << 1
    GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET: int = 1 << 2
    GPU_TEXTUREUSAGE_GRAPHICS_STORAGE_READ: int = 1 << 3
    GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ: int = 1 << 4
    GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE: int = 1 << 5

    # Sampler / Filter / Address
    GPU_FILTER_NEAREST: int = 0
    GPU_FILTER_LINEAR: int = 1
    GPU_SAMPLERMIPMAPMODE_NEAREST: int = 0
    GPU_SAMPLERMIPMAPMODE_LINEAR: int = 1
    GPU_SAMPLERADDRESSMODE_REPEAT: int = 0
    GPU_SAMPLERADDRESSMODE_MIRRORED_REPEAT: int = 1
    GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE: int = 2

    # Pipeline enums
    GPU_PRIMITIVETYPE_TRIANGLELIST: int = 0
    GPU_PRIMITIVETYPE_TRIANGLESTRIP: int = 1
    GPU_PRIMITIVETYPE_LINELIST: int = 2
    GPU_PRIMITIVETYPE_LINESTRIP: int = 3
    GPU_PRIMITIVETYPE_POINTLIST: int = 4
    GPU_FILLMODE_FILL: int = 0
    GPU_FILLMODE_LINE: int = 1
    GPU_CULLMODE_NONE: int = 0
    GPU_CULLMODE_FRONT: int = 1
    GPU_CULLMODE_BACK: int = 2
    GPU_FRONTFACE_COUNTER_CLOCKWISE: int = 0
    GPU_FRONTFACE_CLOCKWISE: int = 1
    GPU_COMPAREOP_INVALID: int = 0
    GPU_COMPAREOP_NEVER: int = 1
    GPU_COMPAREOP_LESS: int = 2
    GPU_COMPAREOP_EQUAL: int = 3
    GPU_COMPAREOP_LESS_OR_EQUAL: int = 4
    GPU_COMPAREOP_GREATER: int = 5
    GPU_COMPAREOP_NOT_EQUAL: int = 6
    GPU_COMPAREOP_GREATER_OR_EQUAL: int = 7
    GPU_COMPAREOP_ALWAYS: int = 8
    GPU_BLENDFACTOR_ZERO: int = 1
    GPU_BLENDFACTOR_ONE: int = 2
    GPU_BLENDFACTOR_SRC_COLOR: int = 3
    GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR: int = 4
    GPU_BLENDFACTOR_DST_COLOR: int = 5
    GPU_BLENDFACTOR_ONE_MINUS_DST_COLOR: int = 6
    GPU_BLENDFACTOR_SRC_ALPHA: int = 7
    GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA: int = 8
    GPU_BLENDFACTOR_DST_ALPHA: int = 9
    GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA: int = 10
    GPU_BLENDOP_ADD: int = 1
    GPU_BLENDOP_SUBTRACT: int = 2
    GPU_BLENDOP_REVERSE_SUBTRACT: int = 3
    GPU_BLENDOP_MIN: int = 4
    GPU_BLENDOP_MAX: int = 5
    GPU_LOADOP_LOAD: int = 0
    GPU_LOADOP_CLEAR: int = 1
    GPU_LOADOP_DONT_CARE: int = 2
    GPU_STOREOP_STORE: int = 0
    GPU_STOREOP_DONT_CARE: int = 1
    GPU_STOREOP_RESOLVE: int = 2
    GPU_STOREOP_RESOLVE_AND_STORE: int = 3
    GPU_INDEXELEMENTSIZE_16BIT: int = 0
    GPU_INDEXELEMENTSIZE_32BIT: int = 1
    GPU_VERTEXELEMENTFORMAT_FLOAT: int = 1
    GPU_VERTEXELEMENTFORMAT_FLOAT2: int = 2
    GPU_VERTEXELEMENTFORMAT_FLOAT3: int = 3
    GPU_VERTEXELEMENTFORMAT_FLOAT4: int = 4
    GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM: int = 5
    GPU_VERTEXINPUTRATE_VERTEX: int = 0
    GPU_VERTEXINPUTRATE_INSTANCE: int = 1

    # C structs
    FColor = MockFColor
    Rect = MockRect
    GPUBuffer = ctypes.c_void_p
    GPUFence = ctypes.c_void_p
    GPUTexture = ctypes.c_void_p
    GPUTexturePointer = ctypes.c_void_p

    GPUBufferBinding = _struct("GPUBufferBinding", [("buffer", ctypes.c_void_p), ("offset", ctypes.c_uint32)])
    GPUBufferCreateInfo = _struct("GPUBufferCreateInfo", [("usage", ctypes.c_uint32), ("size", ctypes.c_uint32)])
    GPUBufferLocation = _struct("GPUBufferLocation", [("buffer", ctypes.c_void_p), ("offset", ctypes.c_uint32)])
    GPUBufferRegion = _struct(
        "GPUBufferRegion", [("buffer", ctypes.c_void_p), ("offset", ctypes.c_uint32), ("size", ctypes.c_uint32)]
    )
    GPUColorTargetBlendState = _struct(
        "GPUColorTargetBlendState",
        [
            ("src_color_blendfactor", ctypes.c_int32),
            ("dst_color_blendfactor", ctypes.c_int32),
            ("color_blend_op", ctypes.c_int32),
            ("src_alpha_blendfactor", ctypes.c_int32),
            ("dst_alpha_blendfactor", ctypes.c_int32),
            ("alpha_blend_op", ctypes.c_int32),
            ("enable_blend", ctypes.c_bool),
        ],
    )
    GPUColorTargetDescription = _struct(
        "GPUColorTargetDescription", [("format", ctypes.c_int32), ("blend_state", GPUColorTargetBlendState)]
    )
    GPUColorTargetInfo = _struct(
        "GPUColorTargetInfo",
        [
            ("texture", ctypes.c_void_p),
            ("mip_level", ctypes.c_uint32),
            ("layer_or_depth_plane", ctypes.c_uint32),
            ("clear_color", MockFColor),
            ("load_op", ctypes.c_int32),
            ("store_op", ctypes.c_int32),
            ("cycle", ctypes.c_bool),
        ],
    )
    GPUComputePipelineCreateInfo = _struct(
        "GPUComputePipelineCreateInfo",
        [
            ("code_size", ctypes.c_size_t),
            ("code", ctypes.POINTER(ctypes.c_uint8)),
            ("entrypoint", ctypes.c_char_p),
            ("format", ctypes.c_uint32),
            ("num_samplers", ctypes.c_uint32),
            ("num_readonly_storage_textures", ctypes.c_uint32),
            ("num_readonly_storage_buffers", ctypes.c_uint32),
            ("num_readwrite_storage_textures", ctypes.c_uint32),
            ("num_readwrite_storage_buffers", ctypes.c_uint32),
            ("num_uniform_buffers", ctypes.c_uint32),
            ("threadcount_x", ctypes.c_uint32),
            ("threadcount_y", ctypes.c_uint32),
            ("threadcount_z", ctypes.c_uint32),
        ],
    )
    GPUDepthStencilState = _struct(
        "GPUDepthStencilState",
        [
            ("compare_op", ctypes.c_int32),
            ("enable_depth_test", ctypes.c_bool),
            ("enable_depth_write", ctypes.c_bool),
            ("enable_stencil_test", ctypes.c_bool),
        ],
    )
    GPUDepthStencilTargetInfo = _struct(
        "GPUDepthStencilTargetInfo",
        [
            ("texture", ctypes.c_void_p),
            ("clear_depth", ctypes.c_float),
            ("load_op", ctypes.c_int32),
            ("store_op", ctypes.c_int32),
            ("stencil_load_op", ctypes.c_int32),
            ("stencil_store_op", ctypes.c_int32),
            ("cycle", ctypes.c_bool),
            ("clear_stencil", ctypes.c_uint8),
        ],
    )
    GPUGraphicsPipelineTargetInfo = _struct(
        "GPUGraphicsPipelineTargetInfo",
        [
            ("color_target_descriptions", ctypes.POINTER(GPUColorTargetDescription)),
            ("num_color_targets", ctypes.c_uint32),
            ("depth_stencil_format", ctypes.c_int32),
            ("has_depth_stencil_target", ctypes.c_bool),
        ],
    )
    GPURasterizerState = _struct(
        "GPURasterizerState",
        [
            ("fill_mode", ctypes.c_int32),
            ("cull_mode", ctypes.c_int32),
            ("front_face", ctypes.c_int32),
            ("depth_bias_constant_factor", ctypes.c_float),
            ("depth_bias_clamp", ctypes.c_float),
            ("depth_bias_slope_factor", ctypes.c_float),
            ("enable_depth_bias", ctypes.c_bool),
            ("enable_depth_clip", ctypes.c_bool),
        ],
    )
    GPUVertexAttribute = _struct(
        "GPUVertexAttribute",
        [
            ("location", ctypes.c_uint32),
            ("buffer_slot", ctypes.c_uint32),
            ("format", ctypes.c_int32),
            ("offset", ctypes.c_uint32),
        ],
    )
    GPUVertexBufferDescription = _struct(
        "GPUVertexBufferDescription",
        [
            ("slot", ctypes.c_uint32),
            ("pitch", ctypes.c_uint32),
            ("input_rate", ctypes.c_int32),
            ("instance_step_rate", ctypes.c_uint32),
        ],
    )
    GPUVertexInputState = _struct(
        "GPUVertexInputState",
        [
            ("vertex_buffer_descriptions", ctypes.POINTER(GPUVertexBufferDescription)),
            ("num_vertex_buffers", ctypes.c_uint32),
            ("vertex_attributes", ctypes.POINTER(GPUVertexAttribute)),
            ("num_vertex_attributes", ctypes.c_uint32),
        ],
    )
    GPUGraphicsPipelineCreateInfo = _struct(
        "GPUGraphicsPipelineCreateInfo",
        [
            ("vertex_shader", ctypes.c_void_p),
            ("fragment_shader", ctypes.c_void_p),
            ("vertex_input_state", GPUVertexInputState),
            ("primitive_type", ctypes.c_int32),
            ("rasterizer_state", GPURasterizerState),
            ("depth_stencil_state", GPUDepthStencilState),
            ("target_info", GPUGraphicsPipelineTargetInfo),
        ],
    )
    GPUSamplerCreateInfo = _struct(
        "GPUSamplerCreateInfo",
        [
            ("min_filter", ctypes.c_int32),
            ("mag_filter", ctypes.c_int32),
            ("mipmap_mode", ctypes.c_int32),
            ("address_mode_u", ctypes.c_int32),
            ("address_mode_v", ctypes.c_int32),
            ("address_mode_w", ctypes.c_int32),
        ],
    )
    GPUShaderCreateInfo = _struct(
        "GPUShaderCreateInfo",
        [
            ("code_size", ctypes.c_size_t),
            ("code", ctypes.POINTER(ctypes.c_uint8)),
            ("entrypoint", ctypes.c_char_p),
            ("format", ctypes.c_uint32),
            ("stage", ctypes.c_int32),
            ("num_samplers", ctypes.c_uint32),
            ("num_storage_textures", ctypes.c_uint32),
            ("num_storage_buffers", ctypes.c_uint32),
            ("num_uniform_buffers", ctypes.c_uint32),
        ],
    )
    GPUStorageBufferReadWriteBinding = _struct(
        "GPUStorageBufferReadWriteBinding", [("buffer", ctypes.c_void_p), ("cycle", ctypes.c_bool)]
    )
    GPUTextureCreateInfo = _struct(
        "GPUTextureCreateInfo",
        [
            ("type", ctypes.c_int32),
            ("format", ctypes.c_int32),
            ("usage", ctypes.c_uint32),
            ("width", ctypes.c_uint32),
            ("height", ctypes.c_uint32),
            ("layer_count_or_depth", ctypes.c_uint32),
            ("num_levels", ctypes.c_uint32),
        ],
    )
    GPUTextureLocation = _struct(
        "GPUTextureLocation",
        [
            ("texture", ctypes.c_void_p),
            ("mip_level", ctypes.c_uint32),
            ("layer", ctypes.c_uint32),
            ("x", ctypes.c_uint32),
            ("y", ctypes.c_uint32),
            ("z", ctypes.c_uint32),
        ],
    )
    GPUTextureRegion = _struct(
        "GPUTextureRegion",
        [
            ("texture", ctypes.c_void_p),
            ("mip_level", ctypes.c_uint32),
            ("layer", ctypes.c_uint32),
            ("x", ctypes.c_uint32),
            ("y", ctypes.c_uint32),
            ("z", ctypes.c_uint32),
            ("w", ctypes.c_uint32),
            ("h", ctypes.c_uint32),
            ("d", ctypes.c_uint32),
        ],
    )
    GPUTextureSamplerBinding = _struct(
        "GPUTextureSamplerBinding", [("texture", ctypes.c_void_p), ("sampler", ctypes.c_void_p)]
    )
    GPUTextureTransferInfo = _struct(
        "GPUTextureTransferInfo",
        [
            ("transfer_buffer", ctypes.c_void_p),
            ("offset", ctypes.c_uint32),
            ("pixels_per_row", ctypes.c_uint32),
            ("rows_per_layer", ctypes.c_uint32),
        ],
    )
    GPUTransferBufferCreateInfo = _struct(
        "GPUTransferBufferCreateInfo", [("usage", ctypes.c_int32), ("size", ctypes.c_uint32)]
    )
    GPUTransferBufferLocation = _struct(
        "GPUTransferBufferLocation", [("transfer_buffer", ctypes.c_void_p), ("offset", ctypes.c_uint32)]
    )
    GPUViewport = _struct(
        "GPUViewport",
        [
            ("x", ctypes.c_float),
            ("y", ctypes.c_float),
            ("w", ctypes.c_float),
            ("h", ctypes.c_float),
            ("min_depth", ctypes.c_float),
            ("max_depth", ctypes.c_float),
        ],
    )

    def __init__(self) -> None:
        self._next_id: int = 100
        self.calls: list[tuple[str, ...]] = []
        self.results: dict[str, bool] = {}
        self.fail_on: dict[str, int] = {}
        self._counts: dict[str, int] = {}
        self.transfer_memory: dict[int, ctypes.Array[ctypes.c_char]] = {}
        self.swapchain_format: int = self.GPU_TEXTUREFORMAT_B8G8R8A8_UNORM
        self.supported_depth_formats: set[int] = {self.GPU_TEXTUREFORMAT_D32_FLOAT}
        self.swapchain_available: bool = True
        self.swapchain_size: tuple[int, int] = (800, 600)
        self.fence_completed: bool = True
        self.driver: bytes = b"mock-gpu"
        self.error_message: bytes = b"mock gpu error"
        self.shader_formats_mask: int = self.GPU_SHADERFORMAT_DXIL | self.GPU_SHADERFORMAT_SPIRV

    def _next_handle(self) -> int:
        handle: int = self._next_id
        self._next_id += 1
        return handle

    def _next_ptr(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(self._next_handle())

    def reset_counts(self) -> None:
        """호출 횟수 카운터를 초기화합니다."""
        self._counts.clear()

    def _should_fail(self, name: str) -> bool:
        self._counts[name] = self._counts.get(name, 0) + 1
        if self.fail_on.get(name) == self._counts[name]:
            return True

        return not self.results.get(name, True)

    def CreateGPUDevice(self, formats: int, debug: bool, name: bytes | None) -> int | None:
        self.calls.append(("CreateGPUDevice", str(formats), str(debug), str(name)))
        if self._should_fail("CreateGPUDevice"):
            return None

        return self._next_handle()

    def DestroyGPUDevice(self, device: int) -> None:
        self.calls.append(("DestroyGPUDevice", str(device)))

    def GetError(self) -> bytes:
        return self.error_message

    def GetGPUDeviceDriver(self, device: int) -> bytes:
        return self.driver

    def GetGPUShaderFormats(self, device: int) -> int:
        return self.shader_formats_mask

    def GPUTextureSupportsFormat(self, device: int, format_: int, type_: int, usage: int) -> bool:
        if usage & self.GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET:
            return format_ in self.supported_depth_formats

        return True

    def WaitForGPUIdle(self, device: int) -> bool:
        self.calls.append(("WaitForGPUIdle", str(device)))
        return not self._should_fail("WaitForGPUIdle")

    def WaitForGPUFences(self, device: int, wait_all: bool, fences: object, count: int) -> bool:
        self.calls.append(("WaitForGPUFences", str(wait_all), str(count)))
        return not self._should_fail("WaitForGPUFences")

    def CreateGPUBuffer(self, device: int, info: Any) -> ctypes.c_void_p | None:
        self.calls.append(("CreateGPUBuffer", str(info._obj.usage), str(info._obj.size)))
        if self._should_fail("CreateGPUBuffer"):
            return None

        return self._next_ptr()

    def ReleaseGPUBuffer(self, device: int, buffer: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUBuffer", str(buffer.value)))

    def CreateGPUTransferBuffer(self, device: int, info: Any) -> ctypes.c_void_p | None:
        size: int = int(info._obj.size)
        self.calls.append(("CreateGPUTransferBuffer", str(info._obj.usage), str(size)))
        if self._should_fail("CreateGPUTransferBuffer"):
            return None

        handle: ctypes.c_void_p = self._next_ptr()
        assert handle.value is not None
        self.transfer_memory[handle.value] = ctypes.create_string_buffer(size)
        return handle

    def MapGPUTransferBuffer(self, device: int, buffer: ctypes.c_void_p, cycle: bool) -> int | None:
        self.calls.append(("MapGPUTransferBuffer", str(buffer.value), str(cycle)))
        if self._should_fail("MapGPUTransferBuffer"):
            return None

        assert buffer.value is not None
        return ctypes.addressof(self.transfer_memory[buffer.value])

    def UnmapGPUTransferBuffer(self, device: int, buffer: ctypes.c_void_p) -> None:
        self.calls.append(("UnmapGPUTransferBuffer", str(buffer.value)))

    def ReleaseGPUTransferBuffer(self, device: int, buffer: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUTransferBuffer", str(buffer.value)))
        if buffer.value is not None:
            self.transfer_memory.pop(buffer.value, None)

    def CreateGPUTexture(self, device: int, info: Any) -> ctypes.c_void_p | None:
        self.calls.append(("CreateGPUTexture", str(info._obj.width), str(info._obj.height)))
        if self._should_fail("CreateGPUTexture"):
            return None

        return self._next_ptr()

    def ReleaseGPUTexture(self, device: int, texture: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUTexture", str(texture.value)))

    def CreateGPUSampler(self, device: int, info: Any) -> ctypes.c_void_p | None:
        self.calls.append(("CreateGPUSampler", str(info._obj.min_filter)))
        if self._should_fail("CreateGPUSampler"):
            return None

        return self._next_ptr()

    def ReleaseGPUSampler(self, device: int, sampler: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUSampler", str(sampler.value)))

    def CreateGPUShader(self, device: int, info: Any) -> ctypes.c_void_p | None:
        self.calls.append(("CreateGPUShader", str(info._obj.stage), str(info._obj.code_size)))
        if self._should_fail("CreateGPUShader"):
            return None

        return self._next_ptr()

    def ReleaseGPUShader(self, device: int, shader: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUShader", str(shader.value)))

    def CreateGPUGraphicsPipeline(self, device: int, info: Any) -> ctypes.c_void_p | None:
        self.calls.append(("CreateGPUGraphicsPipeline",))
        if self._should_fail("CreateGPUGraphicsPipeline"):
            return None

        return self._next_ptr()

    def ReleaseGPUGraphicsPipeline(self, device: int, pipeline: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUGraphicsPipeline", str(pipeline.value)))

    def CreateGPUComputePipeline(self, device: int, info: Any) -> ctypes.c_void_p | None:
        self.calls.append(("CreateGPUComputePipeline",))
        if self._should_fail("CreateGPUComputePipeline"):
            return None

        return self._next_ptr()

    def ReleaseGPUComputePipeline(self, device: int, pipeline: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUComputePipeline", str(pipeline.value)))

    def ClaimWindowForGPUDevice(self, device: int, window: object) -> bool:
        self.calls.append(("ClaimWindowForGPUDevice",))
        return not self._should_fail("ClaimWindowForGPUDevice")

    def ReleaseWindowFromGPUDevice(self, device: int, window: object) -> None:
        self.calls.append(("ReleaseWindowFromGPUDevice",))

    def GetGPUSwapchainTextureFormat(self, device: int, window: object) -> int:
        return self.swapchain_format

    def WaitAndAcquireGPUSwapchainTexture(
        self, command: int, window: object, texture_out: Any, width_out: Any, height_out: Any
    ) -> bool:
        self.calls.append(("WaitAndAcquireGPUSwapchainTexture", str(command)))
        if self._should_fail("WaitAndAcquireGPUSwapchainTexture"):
            return False

        if not self.swapchain_available:
            texture_out._obj.value = None
            return True

        texture_out._obj.value = self._next_handle()
        width_out._obj.value = self.swapchain_size[0]
        height_out._obj.value = self.swapchain_size[1]
        return True

    def AcquireGPUCommandBuffer(self, device: int) -> int | None:
        self.calls.append(("AcquireGPUCommandBuffer", str(device)))
        if self._should_fail("AcquireGPUCommandBuffer"):
            return None

        return self._next_handle()

    def SubmitGPUCommandBuffer(self, command: int) -> bool:
        self.calls.append(("SubmitGPUCommandBuffer", str(command)))
        return not self._should_fail("SubmitGPUCommandBuffer")

    def SubmitGPUCommandBufferAndAcquireFence(self, command: int) -> ctypes.c_void_p | None:
        self.calls.append(("SubmitGPUCommandBufferAndAcquireFence", str(command)))
        if self._should_fail("SubmitGPUCommandBufferAndAcquireFence"):
            return None

        return self._next_ptr()

    def CancelGPUCommandBuffer(self, command: int) -> bool:
        self.calls.append(("CancelGPUCommandBuffer", str(command)))
        return not self._should_fail("CancelGPUCommandBuffer")

    def QueryGPUFence(self, device: int, fence: ctypes.c_void_p) -> bool:
        return self.fence_completed

    def ReleaseGPUFence(self, device: int, fence: ctypes.c_void_p) -> None:
        self.calls.append(("ReleaseGPUFence", str(fence.value)))

    def BeginGPURenderPass(self, command: int, colors: Any, count: int, depth: Any) -> int | None:
        self.calls.append(("BeginGPURenderPass", str(count), str(depth is not None)))
        if self._should_fail("BeginGPURenderPass"):
            return None

        return self._next_handle()

    def EndGPURenderPass(self, render_pass: int) -> None:
        self.calls.append(("EndGPURenderPass", str(render_pass)))

    def BindGPUGraphicsPipeline(self, render_pass: int, pipeline: int) -> None:
        self.calls.append(("BindGPUGraphicsPipeline", str(pipeline)))

    def SetGPUViewport(self, render_pass: int, viewport: Any) -> None:
        self.calls.append(("SetGPUViewport",))

    def SetGPUScissor(self, render_pass: int, scissor: Any) -> None:
        self.calls.append(("SetGPUScissor",))

    def BindGPUVertexBuffers(self, render_pass: int, first_slot: int, bindings: Any, count: int) -> None:
        self.calls.append(("BindGPUVertexBuffers", str(first_slot), str(count)))

    def BindGPUIndexBuffer(self, render_pass: int, binding: Any, element_size: int) -> None:
        self.calls.append(("BindGPUIndexBuffer", str(element_size)))

    def BindGPUFragmentSamplers(self, render_pass: int, first_slot: int, bindings: Any, count: int) -> None:
        self.calls.append(("BindGPUFragmentSamplers", str(first_slot), str(count)))

    def BindGPUVertexStorageBuffers(self, render_pass: int, first_slot: int, buffers: Any, count: int) -> None:
        self.calls.append(("BindGPUVertexStorageBuffers", str(first_slot), str(count)))

    def BindGPUFragmentStorageBuffers(self, render_pass: int, first_slot: int, buffers: Any, count: int) -> None:
        self.calls.append(("BindGPUFragmentStorageBuffers", str(first_slot), str(count)))

    def DrawGPUPrimitives(self, render_pass: int, vertices: int, instances: int, first_v: int, first_i: int) -> None:
        self.calls.append(("DrawGPUPrimitives", str(vertices), str(instances)))

    def DrawGPUIndexedPrimitives(
        self, render_pass: int, indices: int, instances: int, first_idx: int, v_offset: int, first_i: int
    ) -> None:
        self.calls.append(("DrawGPUIndexedPrimitives", str(indices), str(instances)))

    def BeginGPUComputePass(
        self, command: int, textures: Any, tex_count: int, buffers: Any, buf_count: int
    ) -> int | None:
        self.calls.append(("BeginGPUComputePass", str(buf_count)))
        if self._should_fail("BeginGPUComputePass"):
            return None

        return self._next_handle()

    def EndGPUComputePass(self, compute_pass: int) -> None:
        self.calls.append(("EndGPUComputePass", str(compute_pass)))

    def BindGPUComputePipeline(self, compute_pass: int, pipeline: int) -> None:
        self.calls.append(("BindGPUComputePipeline", str(pipeline)))

    def BindGPUComputeStorageBuffers(self, compute_pass: int, first_slot: int, buffers: Any, count: int) -> None:
        self.calls.append(("BindGPUComputeStorageBuffers", str(first_slot), str(count)))

    def DispatchGPUCompute(self, compute_pass: int, gx: int, gy: int, gz: int) -> None:
        self.calls.append(("DispatchGPUCompute", str(gx), str(gy), str(gz)))

    def BeginGPUCopyPass(self, command: int) -> int | None:
        self.calls.append(("BeginGPUCopyPass", str(command)))
        if self._should_fail("BeginGPUCopyPass"):
            return None

        return self._next_handle()

    def EndGPUCopyPass(self, copy_pass: int) -> None:
        self.calls.append(("EndGPUCopyPass", str(copy_pass)))

    def UploadToGPUBuffer(self, copy_pass: int, source: Any, destination: Any, cycle: bool) -> None:
        self.calls.append(("UploadToGPUBuffer", str(cycle)))

    def DownloadFromGPUBuffer(self, copy_pass: int, source: Any, destination: Any) -> None:
        self.calls.append(("DownloadFromGPUBuffer",))

    def CopyGPUBufferToBuffer(self, copy_pass: int, source: Any, destination: Any, size: int, cycle: bool) -> None:
        self.calls.append(("CopyGPUBufferToBuffer", str(size), str(cycle)))

    def UploadToGPUTexture(self, copy_pass: int, source: Any, destination: Any, cycle: bool) -> None:
        self.calls.append(("UploadToGPUTexture", str(cycle)))

    def DownloadFromGPUTexture(self, copy_pass: int, source: Any, destination: Any) -> None:
        self.calls.append(("DownloadFromGPUTexture",))

    def CopyGPUTextureToTexture(
        self, copy_pass: int, source: Any, destination: Any, width: int, height: int, depth: int, cycle: bool
    ) -> None:
        self.calls.append(("CopyGPUTextureToTexture", str(width), str(height), str(depth), str(cycle)))

    def PushGPUVertexUniformData(self, command: int, slot: int, data: bytes, size: int) -> None:
        self.calls.append(("PushGPUVertexUniformData", str(slot), str(size)))

    def PushGPUFragmentUniformData(self, command: int, slot: int, data: bytes, size: int) -> None:
        self.calls.append(("PushGPUFragmentUniformData", str(slot), str(size)))

    def PushGPUComputeUniformData(self, command: int, slot: int, data: bytes, size: int) -> None:
        self.calls.append(("PushGPUComputeUniformData", str(slot), str(size)))


def patch_gpu_sdl(monkeypatch: pytest.MonkeyPatch) -> MockGPUSDL:
    """모든 graphics 모듈의 SDL 참조를 모의 GPU 구현으로 교체합니다."""
    sdl: MockGPUSDL = MockGPUSDL()
    for module in (
        sdl3_helpers_module,
        gpu_buffer,
        gpu_command_buffer,
        gpu_compute_pass,
        gpu_compute_pipeline_module,
        gpu_copy_pass_module,
        gpu_device,
        gpu_fence,
        gpu_graphics_pipeline,
        gpu_render_pass,
        gpu_resource,
        gpu_sampler,
        gpu_shader,
        gpu_swap_chain,
        gpu_texture,
        gpu_transfer_buffer,
        gpu_types,
    ):
        if hasattr(module, "SDL"):
            monkeypatch.setattr(module, "SDL", sdl)

    return sdl
