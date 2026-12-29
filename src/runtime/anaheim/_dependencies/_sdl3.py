"""SDL3 바인딩을 지연 로드하고 내부 이름을 연결합니다."""

from __future__ import annotations

from ctypes import POINTER
from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Protocol


class Window:
    """SDL3 창 포인터를 나타내는 불투명 정적 타입."""


class CDataInt(Protocol):
    """ctypes 단순 정수 래퍼 객체의 최소 계약."""

    value: int


class WindowEvent(Protocol):
    """SDL 창 이벤트 필드의 최소 계약."""

    windowID: int | CDataInt
    data1: int
    data2: int


class Event(Protocol):
    """SDL 이벤트 구조체의 최소 계약."""

    type: int | CDataInt
    window: WindowEvent


class GPUDevice:
    """SDL3 GPU 장치 포인터를 나타내는 불투명 정적 타입."""


class GPUBuffer:
    """SDL3 GPU 버퍼 포인터를 나타내는 불투명 정적 타입."""


class GPUTransferBuffer:
    """SDL3 GPU 전송 버퍼 포인터를 나타내는 불투명 정적 타입."""


class GPUShader:
    """SDL3 GPU 셰이더 포인터를 나타내는 불투명 정적 타입."""


class GPUSampler:
    """SDL3 GPU 샘플러 포인터를 나타내는 불투명 정적 타입."""


class GPUGraphicsPipeline:
    """SDL3 GPU 그래픽스 파이프라인 포인터를 나타내는 불투명 정적 타입."""


class GPUComputePipeline:
    """SDL3 GPU 컴퓨트 파이프라인 포인터를 나타내는 불투명 정적 타입."""


class GPUComputePass:
    """SDL3 GPU 컴퓨트 패스 포인터를 나타내는 불투명 정적 타입."""


class GPUCommandBuffer:
    """SDL3 GPU 명령 버퍼 포인터를 나타내는 불투명 정적 타입."""


class GPURenderPass:
    """SDL3 GPU 렌더 패스 포인터를 나타내는 불투명 정적 타입."""


class GPUCopyPass:
    """SDL3 GPU 복사 패스 포인터를 나타내는 불투명 정적 타입."""


class GPUFence:
    """SDL3 GPU 펜스 포인터를 나타내는 불투명 정적 타입."""


class GPUTexture:
    """SDL3 GPU 텍스처 포인터를 나타내는 불투명 정적 타입."""


_SDL_NAMES: frozenset[str] = frozenset(
    {
        "EVENT_QUIT",
        "EVENT_WINDOW_FIRST",
        "EVENT_WINDOW_LAST",
        "EVENT_WINDOW_CLOSE_REQUESTED",
        "EVENT_WINDOW_FOCUS_GAINED",
        "EVENT_WINDOW_FOCUS_LOST",
        "EVENT_WINDOW_MOVED",
        "EVENT_WINDOW_RESIZED",
        "INIT_VIDEO",
        "WINDOW_HIDDEN",
        "WINDOW_RESIZABLE",
        "WINDOW_BORDERLESS",
        "WINDOW_ALWAYS_ON_TOP",
        "WINDOW_MINIMIZED",
        "PROP_WINDOW_COCOA_WINDOW_POINTER",
        "PROP_WINDOW_WAYLAND_DISPLAY_POINTER",
        "PROP_WINDOW_WAYLAND_SURFACE_POINTER",
        "PROP_WINDOW_WIN32_HWND_POINTER",
        "PROP_WINDOW_X11_DISPLAY_POINTER",
        "PROP_WINDOW_X11_WINDOW_NUMBER",
        "InitSubSystem",
        "QuitSubSystem",
        "GetError",
        "PollEvent",
        "CreateWindow",
        "DestroyWindow",
        "GetWindowID",
        "GetWindowTitle",
        "SetWindowTitle",
        "GetWindowPosition",
        "SetWindowPosition",
        "GetWindowSize",
        "SetWindowSize",
        "GetWindowBordersSize",
        "GetWindowFlags",
        "GetWindowProperties",
        "GetWindowSizeInPixels",
        "GetPointerProperty",
        "GetNumberProperty",
        "SetWindowBordered",
        "SetWindowResizable",
        "SetWindowAlwaysOnTop",
        "ShowWindow",
        "MinimizeWindow",
        "MaximizeWindow",
        "SetWindowFullscreen",
        "FColor",
        "Rect",
        "GPU_BLENDFACTOR_DST_ALPHA",
        "GPU_BLENDFACTOR_DST_COLOR",
        "GPU_BLENDFACTOR_ONE",
        "GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA",
        "GPU_BLENDFACTOR_ONE_MINUS_DST_COLOR",
        "GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA",
        "GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR",
        "GPU_BLENDFACTOR_SRC_ALPHA",
        "GPU_BLENDFACTOR_SRC_COLOR",
        "GPU_BLENDFACTOR_ZERO",
        "GPU_BLENDOP_ADD",
        "GPU_BLENDOP_MAX",
        "GPU_BLENDOP_MIN",
        "GPU_BLENDOP_REVERSE_SUBTRACT",
        "GPU_BLENDOP_SUBTRACT",
        "GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ",
        "GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE",
        "GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ",
        "GPU_BUFFERUSAGE_INDEX",
        "GPU_BUFFERUSAGE_INDIRECT",
        "GPU_BUFFERUSAGE_VERTEX",
        "GPU_COMPAREOP_ALWAYS",
        "GPU_COMPAREOP_EQUAL",
        "GPU_COMPAREOP_GREATER",
        "GPU_COMPAREOP_GREATER_OR_EQUAL",
        "GPU_COMPAREOP_INVALID",
        "GPU_COMPAREOP_LESS",
        "GPU_COMPAREOP_LESS_OR_EQUAL",
        "GPU_COMPAREOP_NEVER",
        "GPU_COMPAREOP_NOT_EQUAL",
        "GPU_CULLMODE_BACK",
        "GPU_CULLMODE_FRONT",
        "GPU_CULLMODE_NONE",
        "GPU_FILLMODE_FILL",
        "GPU_FILLMODE_LINE",
        "GPU_FILTER_LINEAR",
        "GPU_FILTER_NEAREST",
        "GPU_FRONTFACE_CLOCKWISE",
        "GPU_FRONTFACE_COUNTER_CLOCKWISE",
        "GPU_INDEXELEMENTSIZE_16BIT",
        "GPU_INDEXELEMENTSIZE_32BIT",
        "GPU_LOADOP_CLEAR",
        "GPU_LOADOP_DONT_CARE",
        "GPU_LOADOP_LOAD",
        "GPU_PRIMITIVETYPE_LINELIST",
        "GPU_PRIMITIVETYPE_LINESTRIP",
        "GPU_PRIMITIVETYPE_POINTLIST",
        "GPU_PRIMITIVETYPE_TRIANGLELIST",
        "GPU_PRIMITIVETYPE_TRIANGLESTRIP",
        "GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE",
        "GPU_SAMPLERADDRESSMODE_MIRRORED_REPEAT",
        "GPU_SAMPLERADDRESSMODE_REPEAT",
        "GPU_SAMPLERMIPMAPMODE_LINEAR",
        "GPU_SAMPLERMIPMAPMODE_NEAREST",
        "GPU_SHADERFORMAT_DXBC",
        "GPU_SHADERFORMAT_DXIL",
        "GPU_SHADERFORMAT_INVALID",
        "GPU_SHADERFORMAT_METALLIB",
        "GPU_SHADERFORMAT_MSL",
        "GPU_SHADERFORMAT_PRIVATE",
        "GPU_SHADERFORMAT_SPIRV",
        "GPU_SHADERSTAGE_FRAGMENT",
        "GPU_SHADERSTAGE_VERTEX",
        "GPU_STOREOP_DONT_CARE",
        "GPU_STOREOP_RESOLVE",
        "GPU_STOREOP_RESOLVE_AND_STORE",
        "GPU_STOREOP_STORE",
        "GPU_TEXTUREFORMAT_B8G8R8A8_UNORM",
        "GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB",
        "GPU_TEXTUREFORMAT_D16_UNORM",
        "GPU_TEXTUREFORMAT_D24_UNORM",
        "GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT",
        "GPU_TEXTUREFORMAT_D32_FLOAT",
        "GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT",
        "GPU_TEXTUREFORMAT_INVALID",
        "GPU_TEXTUREFORMAT_R8G8B8A8_UNORM",
        "GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB",
        "GPU_TEXTURETYPE_2D",
        "GPU_TEXTURETYPE_2D_ARRAY",
        "GPU_TEXTURETYPE_3D",
        "GPU_TEXTURETYPE_CUBE",
        "GPU_TEXTURETYPE_CUBE_ARRAY",
        "GPU_TEXTUREUSAGE_COLOR_TARGET",
        "GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ",
        "GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE",
        "GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET",
        "GPU_TEXTUREUSAGE_GRAPHICS_STORAGE_READ",
        "GPU_TEXTUREUSAGE_SAMPLER",
        "GPU_TRANSFERBUFFERUSAGE_DOWNLOAD",
        "GPU_TRANSFERBUFFERUSAGE_UPLOAD",
        "GPU_VERTEXELEMENTFORMAT_FLOAT",
        "GPU_VERTEXELEMENTFORMAT_FLOAT2",
        "GPU_VERTEXELEMENTFORMAT_FLOAT3",
        "GPU_VERTEXELEMENTFORMAT_FLOAT4",
        "GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM",
        "GPU_VERTEXINPUTRATE_INSTANCE",
        "GPU_VERTEXINPUTRATE_VERTEX",
        "GPUBufferBinding",
        "GPUBufferCreateInfo",
        "GPUBufferLocation",
        "GPUBufferRegion",
        "GPUColorTargetBlendState",
        "GPUColorTargetDescription",
        "GPUColorTargetInfo",
        "GPUComputePipelineCreateInfo",
        "GPUDepthStencilState",
        "GPUDepthStencilTargetInfo",
        "GPUGraphicsPipelineCreateInfo",
        "GPUGraphicsPipelineTargetInfo",
        "GPURasterizerState",
        "GPUSamplerCreateInfo",
        "GPUShaderCreateInfo",
        "GPUStorageBufferReadWriteBinding",
        "GPUTextureCreateInfo",
        "GPUTextureLocation",
        "GPUTextureRegion",
        "GPUTextureSamplerBinding",
        "GPUTextureTransferInfo",
        "GPUTransferBufferCreateInfo",
        "GPUTransferBufferLocation",
        "GPUVertexAttribute",
        "GPUVertexBufferDescription",
        "GPUVertexInputState",
        "GPUViewport",
        "AcquireGPUCommandBuffer",
        "BeginGPUComputePass",
        "BeginGPUCopyPass",
        "BeginGPURenderPass",
        "BindGPUComputePipeline",
        "BindGPUComputeStorageBuffers",
        "BindGPUFragmentSamplers",
        "BindGPUFragmentStorageBuffers",
        "BindGPUGraphicsPipeline",
        "BindGPUIndexBuffer",
        "BindGPUVertexBuffers",
        "BindGPUVertexStorageBuffers",
        "CancelGPUCommandBuffer",
        "ClaimWindowForGPUDevice",
        "CopyGPUBufferToBuffer",
        "CopyGPUTextureToTexture",
        "CreateGPUBuffer",
        "CreateGPUComputePipeline",
        "CreateGPUDevice",
        "CreateGPUGraphicsPipeline",
        "CreateGPUSampler",
        "CreateGPUShader",
        "CreateGPUTexture",
        "CreateGPUTransferBuffer",
        "DestroyGPUDevice",
        "DispatchGPUCompute",
        "DownloadFromGPUBuffer",
        "DownloadFromGPUTexture",
        "DrawGPUIndexedPrimitives",
        "DrawGPUPrimitives",
        "EndGPUComputePass",
        "EndGPUCopyPass",
        "EndGPURenderPass",
        "GetGPUDeviceDriver",
        "GetGPUShaderFormats",
        "GetGPUSwapchainTextureFormat",
        "GPUTextureSupportsFormat",
        "MapGPUTransferBuffer",
        "PushGPUComputeUniformData",
        "PushGPUFragmentUniformData",
        "PushGPUVertexUniformData",
        "QueryGPUFence",
        "ReleaseGPUBuffer",
        "ReleaseGPUComputePipeline",
        "ReleaseGPUFence",
        "ReleaseGPUGraphicsPipeline",
        "ReleaseGPUSampler",
        "ReleaseGPUShader",
        "ReleaseGPUTexture",
        "ReleaseGPUTransferBuffer",
        "ReleaseWindowFromGPUDevice",
        "SetGPUScissor",
        "SetGPUViewport",
        "SubmitGPUCommandBuffer",
        "SubmitGPUCommandBufferAndAcquireFence",
        "UnmapGPUTransferBuffer",
        "UploadToGPUBuffer",
        "UploadToGPUTexture",
        "WaitAndAcquireGPUSwapchainTexture",
        "WaitForGPUFences",
        "WaitForGPUIdle",
    }
)


@cache
def _load() -> ModuleType:
    return import_module("sdl3")


def __getattr__(name: str) -> object:
    value: object
    if name == "CreateEvent":
        value = _load().SDL_Event
    elif name == "GPUTexturePointer":
        value = POINTER(_load().SDL_GPUTexture)
    elif name in _SDL_NAMES:
        value = getattr(_load(), f"SDL_{name}")
    else:
        raise AttributeError(f"지원하지 않는 SDL3 이름입니다. {name}")

    globals()[name] = value
    return value
