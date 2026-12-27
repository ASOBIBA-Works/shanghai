"""GPUDevice와 하위 리소스·스왑 체인·메시·펜스 래퍼의 동작을 검증합니다."""

from __future__ import annotations

import ctypes
from typing import cast

import pytest

from anaheim.graphics import (
    GPUBuffer,
    GPUBufferOptions,
    GPUBufferUsage,
    GPUColorTargetDescription,
    GPUComputePipeline,
    GPUComputePipelineOptions,
    GPUDevice,
    GPUDeviceOptions,
    GPUGraphicsPipeline,
    GPUGraphicsPipelineOptions,
    GPUIndexElementSize,
    GPUMesh,
    GPUSampler,
    GPUShader,
    GPUShaderFormat,
    GPUShaderOptions,
    GPUShaderStage,
    GPUSwapChain,
    GPUTarget,
    GPUTexture,
    GPUTextureFormat,
    GPUTextureOptions,
    GPUTextureType,
    GPUTextureUsage,
    GPUTransferBuffer,
    GPUTransferBufferOptions,
    GPUTransferBufferUsage,
)
from anaheim.platform import Display

from .conftest import MockSDL
from .mock_gpu_sdl import MockGPUSDL, patch_gpu_sdl


@pytest.fixture
def mock_gpu_sdl(monkeypatch: pytest.MonkeyPatch) -> MockGPUSDL:
    """graphics 모듈용 모의 SDL3 GPU 픽스처를 제공합니다."""
    return patch_gpu_sdl(monkeypatch)


def _make_display(mock_sdl: MockSDL) -> Display:
    handle: object = mock_sdl.add_window(window_id=1)
    return Display(handle)  # type: ignore[arg-type]


def test_device_create_properties_wait_and_idempotent_close(mock_gpu_sdl: MockGPUSDL) -> None:
    """GPUDevice 생성·조회·대기·중복 종료 안전성을 검증합니다."""
    device: GPUDevice = GPUDevice.create(GPUDeviceOptions(debug_mode=True, driver_name="mock"))
    assert device.is_valid
    assert device.driver_name == "mock-gpu"
    assert device.shader_formats == (GPUShaderFormat.DXIL | GPUShaderFormat.SPIRV)
    assert device.supports_texture_format(GPUTextureFormat.D32_FLOAT, GPUTextureUsage.DEPTH_STENCIL_TARGET)
    assert not device.supports_texture_format(GPUTextureFormat.D16_UNORM, GPUTextureUsage.DEPTH_STENCIL_TARGET)

    device.wait_for_idle()
    device.release()
    device.release()
    assert not device.is_valid
    assert sum(1 for call in mock_gpu_sdl.calls if call[0] == "DestroyGPUDevice") == 1


def test_buffer_transfer_round_trip_and_validation(mock_gpu_sdl: MockGPUSDL) -> None:
    """GPUBuffer·GPUTransferBuffer의 검증과 write/read 왕복 복사를 검증합니다."""
    device: GPUDevice = GPUDevice.create()
    with pytest.raises(ValueError, match="양수"):
        device.create_gpu_buffer(GPUBufferOptions(usage=GPUBufferUsage.VERTEX, size=0))

    buffer: GPUBuffer = device.create_gpu_buffer(GPUBufferOptions(usage=GPUBufferUsage.VERTEX, size=16))
    assert buffer.is_valid
    buffer.release(device)
    buffer.release(device)
    assert not buffer.is_valid

    upload: GPUTransferBuffer = device.create_gpu_transfer_buffer(
        GPUTransferBufferOptions(usage=GPUTransferBufferUsage.UPLOAD, size=16)
    )
    upload.write(device, b"abcdef", offset=2)
    with pytest.raises(ValueError, match="다운로드용"):
        upload.read(device, 4)

    download: GPUTransferBuffer = device.create_gpu_transfer_buffer(
        GPUTransferBufferOptions(usage=GPUTransferBufferUsage.DOWNLOAD, size=16)
    )
    upload_handle: ctypes.c_void_p = cast(ctypes.c_void_p, upload._native_handle)
    download_handle: ctypes.c_void_p = cast(ctypes.c_void_p, download._native_handle)
    assert upload_handle.value is not None and download_handle.value is not None
    upload_addr: int = ctypes.addressof(mock_gpu_sdl.transfer_memory[upload_handle.value])
    download_addr: int = ctypes.addressof(mock_gpu_sdl.transfer_memory[download_handle.value])
    ctypes.memmove(download_addr, upload_addr, 16)
    assert download.read(device, 6, offset=2) == b"abcdef"
    with pytest.raises(ValueError, match="업로드용"):
        download.write(device, b"x")

    upload.release(device)
    download.release(device)
    device.release()


def test_texture_target_sampler_shader_and_pipelines(mock_gpu_sdl: MockGPUSDL) -> None:
    """텍스처·타깃·샘플러·셰이더·파이프라인 생성과 입력 검증을 검증합니다."""
    device: GPUDevice = GPUDevice.create()
    color: GPUTexture = device.create_gpu_texture(
        GPUTextureOptions(
            width=64, height=64, texture_format=GPUTextureFormat.R8G8B8A8_UNORM, usage=GPUTextureUsage.COLOR_TARGET
        )
    )
    wrong_depth: GPUTexture = device.create_gpu_texture(
        GPUTextureOptions(
            width=32,
            height=32,
            texture_format=GPUTextureFormat.D32_FLOAT,
            usage=GPUTextureUsage.DEPTH_STENCIL_TARGET,
        )
    )
    with pytest.raises(ValueError, match="layer_count_or_depth는 6이어야"):
        device.create_gpu_texture(
            GPUTextureOptions(
                width=16,
                height=16,
                texture_format=GPUTextureFormat.R8G8B8A8_UNORM,
                usage=GPUTextureUsage.SAMPLER,
                texture_type=GPUTextureType.CUBE,
                layer_count_or_depth=4,
            )
        )
    with pytest.raises(ValueError, match="6의 배수"):
        device.create_gpu_texture(
            GPUTextureOptions(
                width=16,
                height=16,
                texture_format=GPUTextureFormat.R8G8B8A8_UNORM,
                usage=GPUTextureUsage.SAMPLER,
                texture_type=GPUTextureType.CUBE_ARRAY,
                layer_count_or_depth=8,
            )
        )
    tex_3d: GPUTexture = device.create_gpu_texture(
        GPUTextureOptions(
            width=8,
            height=8,
            texture_format=GPUTextureFormat.R8G8B8A8_UNORM,
            usage=GPUTextureUsage.SAMPLER,
            texture_type=GPUTextureType.TEXTURE_3D,
            layer_count_or_depth=4,
        )
    )
    assert tex_3d.depth == 4 and tex_3d.layer_count == 1
    tex_3d.release(device)
    target: GPUTarget = GPUTarget.from_texture(color)
    assert target.size == (64, 64)
    assert target.texture_format is GPUTextureFormat.R8G8B8A8_UNORM

    sampler: GPUSampler = device.create_gpu_sampler()
    vs: GPUShader = device.create_gpu_shader(
        GPUShaderOptions(code=b"vs", shader_format=GPUShaderFormat.DXIL, stage=GPUShaderStage.VERTEX)
    )
    fs: GPUShader = device.create_gpu_shader(
        GPUShaderOptions(code=b"fs", shader_format=GPUShaderFormat.DXIL, stage=GPUShaderStage.FRAGMENT)
    )
    with pytest.raises(ValueError, match="하나 이상"):
        device.create_gpu_graphics_pipeline(
            GPUGraphicsPipelineOptions(vertex_shader=vs, fragment_shader=fs, color_targets=())
        )

    with pytest.raises(ValueError, match="VERTEX"):
        device.create_gpu_graphics_pipeline(
            GPUGraphicsPipelineOptions(
                vertex_shader=fs,
                fragment_shader=fs,
                color_targets=(GPUColorTargetDescription(texture_format=GPUTextureFormat.R8G8B8A8_UNORM),),
            )
        )

    with pytest.raises(ValueError, match="깊이 픽셀 형식"):
        device.create_gpu_graphics_pipeline(
            GPUGraphicsPipelineOptions(
                vertex_shader=vs,
                fragment_shader=fs,
                color_targets=(GPUColorTargetDescription(texture_format=GPUTextureFormat.R8G8B8A8_UNORM),),
                depth_stencil_format=GPUTextureFormat.R8G8B8A8_UNORM,
            )
        )

    gfx: GPUGraphicsPipeline = device.create_gpu_graphics_pipeline(
        GPUGraphicsPipelineOptions(
            vertex_shader=vs,
            fragment_shader=fs,
            color_targets=(GPUColorTargetDescription(texture_format=GPUTextureFormat.R8G8B8A8_UNORM),),
        )
    )
    compute: GPUComputePipeline = device.create_gpu_compute_pipeline(
        GPUComputePipelineOptions(code=b"cs", shader_format=GPUShaderFormat.DXIL, threadcount_x=8)
    )

    compute.release(device)
    gfx.release(device)
    fs.release(device)
    vs.release(device)
    sampler.release(device)
    wrong_depth.release(device)
    color.release(device)
    device.release()


def test_create_mesh_uploads_and_rolls_back_on_partial_failure(mock_gpu_sdl: MockGPUSDL) -> None:
    """create_gpu_mesh 성공 경로와 중간 실패 시 버퍼 누수 없는 롤백을 검증합니다."""
    device: GPUDevice = GPUDevice.create()
    mesh: GPUMesh = device.create_gpu_mesh(b"v" * 24, 12, b"i" * 12, GPUIndexElementSize.UINT32)
    assert mesh.is_valid
    assert mesh.vertex_count == 2
    assert mesh.index_count == 3
    mesh.release(device)
    assert not mesh.is_valid

    mock_gpu_sdl.calls.clear()
    mock_gpu_sdl.reset_counts()
    mock_gpu_sdl.fail_on["CreateGPUTransferBuffer"] = 2
    with pytest.raises(RuntimeError, match="전송 버퍼 생성"):
        device.create_gpu_mesh(b"v" * 24, 12, b"i" * 12)

    assert sum(1 for call in mock_gpu_sdl.calls if call[0] == "ReleaseGPUBuffer") == 2
    assert sum(1 for call in mock_gpu_sdl.calls if call[0] == "ReleaseGPUTransferBuffer") == 1
    device.release()


def test_swap_chain_rollback_resize_and_minimized(mock_gpu_sdl: MockGPUSDL, mock_sdl: MockSDL) -> None:
    """스왑 체인 생성 실패 롤백, 최소화 None 반환, 리사이즈 깊이 텍스처 재생성을 검증합니다."""
    display: Display = _make_display(mock_sdl)
    device: GPUDevice = GPUDevice.create()

    mock_gpu_sdl.swapchain_format = mock_gpu_sdl.GPU_TEXTUREFORMAT_INVALID
    with pytest.raises(RuntimeError, match="컬러 픽셀 형식"):
        device.create_gpu_swap_chain(display)
    assert any(call[0] == "ReleaseWindowFromGPUDevice" for call in mock_gpu_sdl.calls)

    mock_gpu_sdl.calls.clear()
    mock_gpu_sdl.swapchain_format = mock_gpu_sdl.GPU_TEXTUREFORMAT_B8G8R8A8_UNORM
    swap_chain: GPUSwapChain = device.create_gpu_swap_chain(display)

    mock_gpu_sdl.swapchain_available = False
    command = device.create_gpu_command_buffer()
    assert swap_chain.acquire_color_target(command) is None
    command.cancel()

    mock_gpu_sdl.swapchain_available = True
    mock_gpu_sdl.swapchain_size = (0, 0)
    command = device.create_gpu_command_buffer()
    assert swap_chain.acquire_color_target(command) is None
    command.cancel()

    mock_gpu_sdl.swapchain_size = (800, 600)
    command = device.create_gpu_command_buffer()
    color1 = swap_chain.acquire_color_target(command)
    assert color1 is not None
    depth1 = swap_chain.acquire_depth_target(device, color1.size)
    assert color1.size == (800, 600) and depth1.size == (800, 600)
    assert color1.texture_format is GPUTextureFormat.B8G8R8A8_UNORM
    assert depth1.texture_format is GPUTextureFormat.D32_FLOAT
    command.submit()

    mock_gpu_sdl.swapchain_size = (1024, 768)
    command = device.create_gpu_command_buffer()
    color2 = swap_chain.acquire_color_target(command)
    assert color2 is not None
    depth2 = swap_chain.acquire_depth_target(device, color2.size)
    assert color2.size == (1024, 768) and depth2.size == (1024, 768)
    command.submit()
    assert sum(1 for call in mock_gpu_sdl.calls if call[0] == "CreateGPUTexture") == 2
    assert sum(1 for call in mock_gpu_sdl.calls if call[0] == "ReleaseGPUTexture") == 1

    swap_chain.release(device)
    device.release()
