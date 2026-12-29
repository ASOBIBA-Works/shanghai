"""SDL3 바인딩에서 사용하는 Python 호출 계약을 정의합니다."""

from ctypes import Structure, c_void_p
from typing import Protocol

class Window: ...

class CDataInt(Protocol):
    value: int

class WindowEvent(Protocol):
    windowID: int | CDataInt
    data1: int
    data2: int

class Event(Protocol):
    type: int | CDataInt
    window: WindowEvent

class FColor(Structure):
    def __init__(self, r: float = ..., g: float = ..., b: float = ..., a: float = ..., /) -> None: ...

class Rect(Structure):
    def __init__(self, *, x: int = ..., y: int = ..., w: int = ..., h: int = ...) -> None: ...

class GPUDevice: ...
class GPUBuffer(c_void_p): ...
class GPUTransferBuffer: ...
class GPUShader: ...
class GPUSampler: ...
class GPUGraphicsPipeline: ...
class GPUComputePipeline: ...
class GPUComputePass: ...
class GPUCommandBuffer: ...
class GPURenderPass: ...
class GPUCopyPass: ...
class GPUFence(c_void_p): ...
class GPUTexture(c_void_p): ...

GPUTexturePointer: type[GPUTexture]

class GPUBufferBinding(Structure):
    def __init__(self, *, buffer: GPUBuffer | None = ..., offset: int = ...) -> None: ...

class GPUBufferCreateInfo(Structure):
    def __init__(self, *, usage: int = ..., size: int = ...) -> None: ...

class GPUBufferLocation(Structure):
    def __init__(self, *, buffer: GPUBuffer | None = ..., offset: int = ...) -> None: ...

class GPUBufferRegion(Structure):
    def __init__(self, *, buffer: GPUBuffer | None = ..., offset: int = ..., size: int = ...) -> None: ...

class GPUColorTargetBlendState(Structure):
    def __init__(
        self,
        *,
        src_color_blendfactor: int = ...,
        dst_color_blendfactor: int = ...,
        color_blend_op: int = ...,
        src_alpha_blendfactor: int = ...,
        dst_alpha_blendfactor: int = ...,
        alpha_blend_op: int = ...,
        enable_blend: bool = ...,
    ) -> None: ...

class GPUColorTargetDescription(Structure):
    def __init__(self, *, format: int = ..., blend_state: GPUColorTargetBlendState = ...) -> None: ...

class GPUColorTargetInfo(Structure):
    def __init__(
        self,
        *,
        texture: GPUTexture | None = ...,
        mip_level: int = ...,
        layer_or_depth_plane: int = ...,
        clear_color: FColor = ...,
        load_op: int = ...,
        store_op: int = ...,
        cycle: bool = ...,
    ) -> None: ...

class GPUComputePipelineCreateInfo(Structure):
    def __init__(
        self,
        *,
        code_size: int = ...,
        code: object = ...,
        entrypoint: bytes = ...,
        format: int = ...,
        num_samplers: int = ...,
        num_readonly_storage_textures: int = ...,
        num_readonly_storage_buffers: int = ...,
        num_readwrite_storage_textures: int = ...,
        num_readwrite_storage_buffers: int = ...,
        num_uniform_buffers: int = ...,
        threadcount_x: int = ...,
        threadcount_y: int = ...,
        threadcount_z: int = ...,
    ) -> None: ...

class GPUDepthStencilState(Structure):
    def __init__(
        self,
        *,
        compare_op: int = ...,
        enable_depth_test: bool = ...,
        enable_depth_write: bool = ...,
        enable_stencil_test: bool = ...,
    ) -> None: ...

class GPUDepthStencilTargetInfo(Structure):
    def __init__(
        self,
        *,
        texture: GPUTexture | None = ...,
        clear_depth: float = ...,
        load_op: int = ...,
        store_op: int = ...,
        stencil_load_op: int = ...,
        stencil_store_op: int = ...,
        cycle: bool = ...,
        clear_stencil: int = ...,
    ) -> None: ...

class GPUGraphicsPipelineCreateInfo(Structure):
    def __init__(
        self,
        *,
        vertex_shader: GPUShader | None = ...,
        fragment_shader: GPUShader | None = ...,
        vertex_input_state: GPUVertexInputState = ...,
        primitive_type: int = ...,
        rasterizer_state: GPURasterizerState = ...,
        depth_stencil_state: GPUDepthStencilState = ...,
        target_info: GPUGraphicsPipelineTargetInfo = ...,
    ) -> None: ...

class GPUGraphicsPipelineTargetInfo(Structure):
    def __init__(
        self,
        *,
        color_target_descriptions: object = ...,
        num_color_targets: int = ...,
        depth_stencil_format: int = ...,
        has_depth_stencil_target: bool = ...,
    ) -> None: ...

class GPURasterizerState(Structure):
    def __init__(
        self,
        *,
        fill_mode: int = ...,
        cull_mode: int = ...,
        front_face: int = ...,
        depth_bias_constant_factor: float = ...,
        depth_bias_clamp: float = ...,
        depth_bias_slope_factor: float = ...,
        enable_depth_bias: bool = ...,
        enable_depth_clip: bool = ...,
    ) -> None: ...

class GPUSamplerCreateInfo(Structure):
    def __init__(
        self,
        *,
        min_filter: int = ...,
        mag_filter: int = ...,
        mipmap_mode: int = ...,
        address_mode_u: int = ...,
        address_mode_v: int = ...,
        address_mode_w: int = ...,
    ) -> None: ...

class GPUShaderCreateInfo(Structure):
    def __init__(
        self,
        *,
        code_size: int = ...,
        code: object = ...,
        entrypoint: bytes = ...,
        format: int = ...,
        stage: int = ...,
        num_samplers: int = ...,
        num_storage_textures: int = ...,
        num_storage_buffers: int = ...,
        num_uniform_buffers: int = ...,
    ) -> None: ...

class GPUStorageBufferReadWriteBinding(Structure):
    def __init__(self, *, buffer: GPUBuffer | None = ..., cycle: bool = ...) -> None: ...

class GPUTextureCreateInfo(Structure):
    def __init__(
        self,
        *,
        type: int = ...,
        format: int = ...,
        usage: int = ...,
        width: int = ...,
        height: int = ...,
        layer_count_or_depth: int = ...,
        num_levels: int = ...,
    ) -> None: ...

class GPUTextureLocation(Structure):
    def __init__(
        self,
        *,
        texture: GPUTexture | None = ...,
        mip_level: int = ...,
        layer: int = ...,
        x: int = ...,
        y: int = ...,
        z: int = ...,
    ) -> None: ...

class GPUTextureRegion(Structure):
    def __init__(
        self,
        *,
        texture: GPUTexture | None = ...,
        mip_level: int = ...,
        layer: int = ...,
        x: int = ...,
        y: int = ...,
        z: int = ...,
        w: int = ...,
        h: int = ...,
        d: int = ...,
    ) -> None: ...

class GPUTextureSamplerBinding(Structure):
    def __init__(self, *, texture: GPUTexture | None = ..., sampler: GPUSampler | None = ...) -> None: ...

class GPUTextureTransferInfo(Structure):
    def __init__(
        self,
        *,
        transfer_buffer: GPUTransferBuffer | None = ...,
        offset: int = ...,
        pixels_per_row: int = ...,
        rows_per_layer: int = ...,
    ) -> None: ...

class GPUTransferBufferCreateInfo(Structure):
    def __init__(self, *, usage: int = ..., size: int = ...) -> None: ...

class GPUTransferBufferLocation(Structure):
    def __init__(self, *, transfer_buffer: GPUTransferBuffer | None = ..., offset: int = ...) -> None: ...

class GPUVertexAttribute(Structure):
    def __init__(
        self, *, location: int = ..., buffer_slot: int = ..., format: int = ..., offset: int = ...
    ) -> None: ...

class GPUVertexBufferDescription(Structure):
    def __init__(
        self, *, slot: int = ..., pitch: int = ..., input_rate: int = ..., instance_step_rate: int = ...
    ) -> None: ...

class GPUVertexInputState(Structure):
    def __init__(
        self,
        *,
        vertex_buffer_descriptions: object = ...,
        num_vertex_buffers: int = ...,
        vertex_attributes: object = ...,
        num_vertex_attributes: int = ...,
    ) -> None: ...

class GPUViewport(Structure):
    def __init__(
        self,
        *,
        x: float = ...,
        y: float = ...,
        w: float = ...,
        h: float = ...,
        min_depth: float = ...,
        max_depth: float = ...,
    ) -> None: ...

EVENT_QUIT: int
EVENT_WINDOW_FIRST: int
EVENT_WINDOW_LAST: int
EVENT_WINDOW_CLOSE_REQUESTED: int
EVENT_WINDOW_FOCUS_GAINED: int
EVENT_WINDOW_FOCUS_LOST: int
EVENT_WINDOW_MOVED: int
EVENT_WINDOW_RESIZED: int
INIT_VIDEO: int
WINDOW_HIDDEN: int
WINDOW_RESIZABLE: int
WINDOW_BORDERLESS: int
WINDOW_ALWAYS_ON_TOP: int
WINDOW_MINIMIZED: int
PROP_WINDOW_COCOA_WINDOW_POINTER: bytes
PROP_WINDOW_WAYLAND_DISPLAY_POINTER: bytes
PROP_WINDOW_WAYLAND_SURFACE_POINTER: bytes
PROP_WINDOW_WIN32_HWND_POINTER: bytes
PROP_WINDOW_X11_DISPLAY_POINTER: bytes
PROP_WINDOW_X11_WINDOW_NUMBER: bytes
GPU_BLENDFACTOR_DST_ALPHA: int
GPU_BLENDFACTOR_DST_COLOR: int
GPU_BLENDFACTOR_ONE: int
GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA: int
GPU_BLENDFACTOR_ONE_MINUS_DST_COLOR: int
GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA: int
GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR: int
GPU_BLENDFACTOR_SRC_ALPHA: int
GPU_BLENDFACTOR_SRC_COLOR: int
GPU_BLENDFACTOR_ZERO: int
GPU_BLENDOP_ADD: int
GPU_BLENDOP_MAX: int
GPU_BLENDOP_MIN: int
GPU_BLENDOP_REVERSE_SUBTRACT: int
GPU_BLENDOP_SUBTRACT: int
GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ: int
GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE: int
GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ: int
GPU_BUFFERUSAGE_INDEX: int
GPU_BUFFERUSAGE_INDIRECT: int
GPU_BUFFERUSAGE_VERTEX: int
GPU_COMPAREOP_ALWAYS: int
GPU_COMPAREOP_EQUAL: int
GPU_COMPAREOP_GREATER: int
GPU_COMPAREOP_GREATER_OR_EQUAL: int
GPU_COMPAREOP_INVALID: int
GPU_COMPAREOP_LESS: int
GPU_COMPAREOP_LESS_OR_EQUAL: int
GPU_COMPAREOP_NEVER: int
GPU_COMPAREOP_NOT_EQUAL: int
GPU_CULLMODE_BACK: int
GPU_CULLMODE_FRONT: int
GPU_CULLMODE_NONE: int
GPU_FILLMODE_FILL: int
GPU_FILLMODE_LINE: int
GPU_FILTER_LINEAR: int
GPU_FILTER_NEAREST: int
GPU_FRONTFACE_CLOCKWISE: int
GPU_FRONTFACE_COUNTER_CLOCKWISE: int
GPU_INDEXELEMENTSIZE_16BIT: int
GPU_INDEXELEMENTSIZE_32BIT: int
GPU_LOADOP_CLEAR: int
GPU_LOADOP_DONT_CARE: int
GPU_LOADOP_LOAD: int
GPU_PRIMITIVETYPE_LINELIST: int
GPU_PRIMITIVETYPE_LINESTRIP: int
GPU_PRIMITIVETYPE_POINTLIST: int
GPU_PRIMITIVETYPE_TRIANGLELIST: int
GPU_PRIMITIVETYPE_TRIANGLESTRIP: int
GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE: int
GPU_SAMPLERADDRESSMODE_MIRRORED_REPEAT: int
GPU_SAMPLERADDRESSMODE_REPEAT: int
GPU_SAMPLERMIPMAPMODE_LINEAR: int
GPU_SAMPLERMIPMAPMODE_NEAREST: int
GPU_SHADERFORMAT_DXBC: int
GPU_SHADERFORMAT_DXIL: int
GPU_SHADERFORMAT_INVALID: int
GPU_SHADERFORMAT_METALLIB: int
GPU_SHADERFORMAT_MSL: int
GPU_SHADERFORMAT_PRIVATE: int
GPU_SHADERFORMAT_SPIRV: int
GPU_SHADERSTAGE_FRAGMENT: int
GPU_SHADERSTAGE_VERTEX: int
GPU_STOREOP_DONT_CARE: int
GPU_STOREOP_RESOLVE: int
GPU_STOREOP_RESOLVE_AND_STORE: int
GPU_STOREOP_STORE: int
GPU_TEXTUREFORMAT_B8G8R8A8_UNORM: int
GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB: int
GPU_TEXTUREFORMAT_D16_UNORM: int
GPU_TEXTUREFORMAT_D24_UNORM: int
GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT: int
GPU_TEXTUREFORMAT_D32_FLOAT: int
GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT: int
GPU_TEXTUREFORMAT_INVALID: int
GPU_TEXTUREFORMAT_R8G8B8A8_UNORM: int
GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB: int
GPU_TEXTURETYPE_2D: int
GPU_TEXTURETYPE_2D_ARRAY: int
GPU_TEXTURETYPE_3D: int
GPU_TEXTURETYPE_CUBE: int
GPU_TEXTURETYPE_CUBE_ARRAY: int
GPU_TEXTUREUSAGE_COLOR_TARGET: int
GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ: int
GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE: int
GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET: int
GPU_TEXTUREUSAGE_GRAPHICS_STORAGE_READ: int
GPU_TEXTUREUSAGE_SAMPLER: int
GPU_TRANSFERBUFFERUSAGE_DOWNLOAD: int
GPU_TRANSFERBUFFERUSAGE_UPLOAD: int
GPU_VERTEXELEMENTFORMAT_FLOAT: int
GPU_VERTEXELEMENTFORMAT_FLOAT2: int
GPU_VERTEXELEMENTFORMAT_FLOAT3: int
GPU_VERTEXELEMENTFORMAT_FLOAT4: int
GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM: int
GPU_VERTEXINPUTRATE_INSTANCE: int
GPU_VERTEXINPUTRATE_VERTEX: int

def InitSubSystem(flags: int, /) -> bool: ...
def QuitSubSystem(flags: int, /) -> None: ...
def GetError() -> bytes | None: ...
def CreateEvent() -> Event: ...
def PollEvent(event: object, /) -> bool: ...
def CreateWindow(title: bytes, w: int, h: int, flags: int, /) -> Window | None: ...
def DestroyWindow(window: Window, /) -> None: ...
def GetWindowID(window: Window, /) -> int | CDataInt: ...
def GetWindowTitle(window: Window, /) -> bytes | None: ...
def SetWindowTitle(window: Window, title: bytes, /) -> bool: ...
def GetWindowPosition(window: Window, x: object, y: object, /) -> bool: ...
def SetWindowPosition(window: Window, x: int, y: int, /) -> bool: ...
def GetWindowSize(window: Window, w: object, h: object, /) -> bool: ...
def SetWindowSize(window: Window, w: int, h: int, /) -> bool: ...
def GetWindowBordersSize(window: Window, top: object, left: object, bottom: object, right: object, /) -> bool: ...
def GetWindowFlags(window: Window, /) -> int | CDataInt: ...
def GetWindowProperties(window: Window, /) -> int | CDataInt: ...
def GetWindowSizeInPixels(window: Window, w: object, h: object, /) -> bool: ...
def GetPointerProperty(properties: int, name: bytes, default: None, /) -> int | None: ...
def GetNumberProperty(properties: int, name: bytes, default: int, /) -> int | CDataInt: ...
def SetWindowBordered(window: Window, bordered: bool, /) -> bool: ...
def SetWindowResizable(window: Window, resizable: bool, /) -> bool: ...
def SetWindowAlwaysOnTop(window: Window, on_top: bool, /) -> bool: ...
def ShowWindow(window: Window, /) -> bool: ...
def MinimizeWindow(window: Window, /) -> bool: ...
def MaximizeWindow(window: Window, /) -> bool: ...
def SetWindowFullscreen(window: Window, fullscreen: bool, /) -> bool: ...
def AcquireGPUCommandBuffer(device: GPUDevice, /) -> GPUCommandBuffer | None: ...
def BeginGPUComputePass(
    command: GPUCommandBuffer, textures: object, texture_count: int, buffers: object, buffer_count: int, /
) -> GPUComputePass | None: ...
def BeginGPUCopyPass(command: GPUCommandBuffer, /) -> GPUCopyPass | None: ...
def BeginGPURenderPass(
    command: GPUCommandBuffer, colors: object, count: int, depth: object, /
) -> GPURenderPass | None: ...
def BindGPUComputePipeline(compute_pass: GPUComputePass, pipeline: GPUComputePipeline, /) -> None: ...
def BindGPUComputeStorageBuffers(compute_pass: GPUComputePass, slot: int, buffers: object, count: int, /) -> None: ...
def BindGPUFragmentSamplers(render_pass: GPURenderPass, first_slot: int, bindings: object, count: int, /) -> None: ...
def BindGPUFragmentStorageBuffers(render_pass: GPURenderPass, slot: int, buffers: object, count: int, /) -> None: ...
def BindGPUGraphicsPipeline(render_pass: GPURenderPass, pipeline: GPUGraphicsPipeline, /) -> None: ...
def BindGPUIndexBuffer(render_pass: GPURenderPass, binding: object, element_size: int, /) -> None: ...
def BindGPUVertexBuffers(render_pass: GPURenderPass, first_slot: int, bindings: object, count: int, /) -> None: ...
def BindGPUVertexStorageBuffers(render_pass: GPURenderPass, slot: int, buffers: object, count: int, /) -> None: ...
def CancelGPUCommandBuffer(command: GPUCommandBuffer, /) -> bool: ...
def ClaimWindowForGPUDevice(device: GPUDevice, window: Window, /) -> bool: ...
def CopyGPUBufferToBuffer(
    copy_pass: GPUCopyPass, source: object, destination: object, size: int, cycle: bool, /
) -> None: ...
def CopyGPUTextureToTexture(
    copy_pass: GPUCopyPass, source: object, destination: object, width: int, height: int, depth: int, cycle: bool, /
) -> None: ...
def CreateGPUBuffer(device: GPUDevice, info: object, /) -> GPUBuffer | None: ...
def CreateGPUComputePipeline(device: GPUDevice, info: object, /) -> GPUComputePipeline | None: ...
def CreateGPUDevice(formats: int, debug: bool, name: bytes | None, /) -> GPUDevice | None: ...
def CreateGPUGraphicsPipeline(device: GPUDevice, info: object, /) -> GPUGraphicsPipeline | None: ...
def CreateGPUSampler(device: GPUDevice, info: object, /) -> GPUSampler | None: ...
def CreateGPUShader(device: GPUDevice, info: object, /) -> GPUShader | None: ...
def CreateGPUTexture(device: GPUDevice, info: object, /) -> GPUTexture | None: ...
def CreateGPUTransferBuffer(device: GPUDevice, info: object, /) -> GPUTransferBuffer | None: ...
def DestroyGPUDevice(device: GPUDevice, /) -> None: ...
def DispatchGPUCompute(compute_pass: GPUComputePass, groups_x: int, groups_y: int, groups_z: int, /) -> None: ...
def DownloadFromGPUBuffer(copy_pass: GPUCopyPass, source: object, destination: object, /) -> None: ...
def DownloadFromGPUTexture(copy_pass: GPUCopyPass, source: object, destination: object, /) -> None: ...
def DrawGPUIndexedPrimitives(
    render_pass: GPURenderPass,
    indices: int,
    instances: int,
    first_index: int,
    vertex_offset: int,
    first_instance: int,
    /,
) -> None: ...
def DrawGPUPrimitives(
    render_pass: GPURenderPass, vertices: int, instances: int, first_vertex: int, first_instance: int, /
) -> None: ...
def EndGPUComputePass(compute_pass: GPUComputePass, /) -> None: ...
def EndGPUCopyPass(copy_pass: GPUCopyPass, /) -> None: ...
def EndGPURenderPass(render_pass: GPURenderPass, /) -> None: ...
def GetGPUDeviceDriver(device: GPUDevice, /) -> bytes | None: ...
def GetGPUShaderFormats(device: GPUDevice, /) -> int | CDataInt: ...
def GetGPUSwapchainTextureFormat(device: GPUDevice, window: Window, /) -> int | CDataInt: ...
def GPUTextureSupportsFormat(device: GPUDevice, format: int, type: int, usage: int, /) -> bool: ...
def MapGPUTransferBuffer(device: GPUDevice, buffer: GPUTransferBuffer, cycle: bool, /) -> int | None: ...
def PushGPUComputeUniformData(command: GPUCommandBuffer, slot: int, data: bytes, size: int, /) -> None: ...
def PushGPUFragmentUniformData(command: GPUCommandBuffer, slot: int, data: bytes, size: int, /) -> None: ...
def PushGPUVertexUniformData(command: GPUCommandBuffer, slot: int, data: bytes, size: int, /) -> None: ...
def QueryGPUFence(device: GPUDevice, fence: GPUFence, /) -> bool: ...
def ReleaseGPUBuffer(device: GPUDevice, buffer: GPUBuffer, /) -> None: ...
def ReleaseGPUComputePipeline(device: GPUDevice, pipeline: GPUComputePipeline, /) -> None: ...
def ReleaseGPUFence(device: GPUDevice, fence: GPUFence, /) -> None: ...
def ReleaseGPUGraphicsPipeline(device: GPUDevice, pipeline: GPUGraphicsPipeline, /) -> None: ...
def ReleaseGPUSampler(device: GPUDevice, sampler: GPUSampler, /) -> None: ...
def ReleaseGPUShader(device: GPUDevice, shader: GPUShader, /) -> None: ...
def ReleaseGPUTexture(device: GPUDevice, texture: GPUTexture, /) -> None: ...
def ReleaseGPUTransferBuffer(device: GPUDevice, buffer: GPUTransferBuffer, /) -> None: ...
def ReleaseWindowFromGPUDevice(device: GPUDevice, window: Window, /) -> None: ...
def SetGPUScissor(render_pass: GPURenderPass, scissor: object, /) -> None: ...
def SetGPUViewport(render_pass: GPURenderPass, viewport: object, /) -> None: ...
def SubmitGPUCommandBuffer(command: GPUCommandBuffer, /) -> bool: ...
def SubmitGPUCommandBufferAndAcquireFence(command: GPUCommandBuffer, /) -> GPUFence | None: ...
def UnmapGPUTransferBuffer(device: GPUDevice, buffer: GPUTransferBuffer, /) -> None: ...
def UploadToGPUBuffer(copy_pass: GPUCopyPass, source: object, destination: object, cycle: bool, /) -> None: ...
def UploadToGPUTexture(copy_pass: GPUCopyPass, source: object, destination: object, cycle: bool, /) -> None: ...
def WaitAndAcquireGPUSwapchainTexture(
    command: GPUCommandBuffer, window: Window, texture: object, width: object, height: object, /
) -> bool: ...
def WaitForGPUFences(device: GPUDevice, wait_all: bool, fences: object, count: int, /) -> bool: ...
def WaitForGPUIdle(device: GPUDevice, /) -> bool: ...
