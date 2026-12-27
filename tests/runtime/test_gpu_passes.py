"""GPUCommandBuffer 및 렌더·컴퓨트·복사 패스의 수명과 명령 기록을 검증합니다."""

from __future__ import annotations

import pytest

from anaheim.graphics import (
    GPUBufferLocation,
    GPUBufferOptions,
    GPUBufferUsage,
    GPUColorTargetDescription,
    GPUColorTargetOptions,
    GPUCommandBuffer,
    GPUComputePipelineOptions,
    GPUDepthStencilTargetOptions,
    GPUDevice,
    GPUFence,
    GPUGraphicsPipelineOptions,
    GPURect,
    GPUShaderFormat,
    GPUShaderOptions,
    GPUShaderStage,
    GPUStorageBufferReadWriteBinding,
    GPUTarget,
    GPUTextureFormat,
    GPUTextureLocation,
    GPUTextureOptions,
    GPUTextureTransferInfo,
    GPUTextureUsage,
    GPUTransferBufferLocation,
    GPUTransferBufferOptions,
    GPUTransferBufferUsage,
    GPUViewport,
)

from .mock_gpu_sdl import MockGPUSDL, patch_gpu_sdl


@pytest.fixture
def mock_gpu_sdl(monkeypatch: pytest.MonkeyPatch) -> MockGPUSDL:
    """graphics 모듈용 모의 SDL3 GPU 픽스처를 제공합니다."""
    return patch_gpu_sdl(monkeypatch)


def test_command_buffer_pass_guards_and_fence_lifecycle(mock_gpu_sdl: MockGPUSDL) -> None:
    """활성 패스 중복 방지, 깊이 타깃 검증 및 펜스 제출·대기·해제를 검증합니다."""
    device: GPUDevice = GPUDevice.create()
    color = device.create_gpu_texture(
        GPUTextureOptions(
            width=64, height=64, texture_format=GPUTextureFormat.R8G8B8A8_UNORM, usage=GPUTextureUsage.COLOR_TARGET
        )
    )
    wrong_depth = device.create_gpu_texture(
        GPUTextureOptions(
            width=32,
            height=32,
            texture_format=GPUTextureFormat.D32_FLOAT,
            usage=GPUTextureUsage.DEPTH_STENCIL_TARGET,
        )
    )
    depth = device.create_gpu_texture(
        GPUTextureOptions(
            width=64,
            height=64,
            texture_format=GPUTextureFormat.D32_FLOAT,
            usage=GPUTextureUsage.DEPTH_STENCIL_TARGET,
        )
    )
    color_target: GPUTarget = GPUTarget.from_texture(color)
    wrong_depth_target: GPUTarget = GPUTarget.from_texture(wrong_depth)
    depth_target: GPUTarget = GPUTarget.from_texture(depth)
    command: GPUCommandBuffer = device.create_gpu_command_buffer()

    with (
        pytest.raises(ValueError, match="픽셀 크기"),
        command.render_pass(
            GPUColorTargetOptions(target=color_target), GPUDepthStencilTargetOptions(target=wrong_depth_target)
        ),
    ):
        pass

    with (
        pytest.raises(ValueError, match="깊이 픽셀 형식"),
        command.render_pass(
            GPUColorTargetOptions(target=color_target), GPUDepthStencilTargetOptions(target=color_target)
        ),
    ):
        pass

    with command.render_pass(
        GPUColorTargetOptions(target=color_target), GPUDepthStencilTargetOptions(target=depth_target)
    ) as render_pass:
        with pytest.raises(RuntimeError, match="진행 중인 GPU 패스"), command.copy_pass():
            pass
        with pytest.raises(RuntimeError, match="진행 중인 GPU 패스"):
            command.submit()

    with pytest.raises(RuntimeError, match="이미 종료"):
        render_pass.set_scissor(GPURect(0, 0, 10, 10))

    fence: GPUFence = command.submit_and_acquire_fence()
    assert not command.is_valid
    assert fence.is_completed(device)
    fence.wait(device)
    device.wait_for_fences([fence])
    fence.release(device)
    assert not fence.is_valid

    depth.release(device)
    wrong_depth.release(device)
    color.release(device)
    device.release()


def test_render_compute_copy_pass_commands(mock_gpu_sdl: MockGPUSDL) -> None:
    """렌더·컴퓨트·복사 패스의 주요 바인딩 및 디스패치·전송 명령을 검증합니다."""
    device: GPUDevice = GPUDevice.create()
    color = device.create_gpu_texture(
        GPUTextureOptions(
            width=64, height=64, texture_format=GPUTextureFormat.R8G8B8A8_UNORM, usage=GPUTextureUsage.COLOR_TARGET
        )
    )
    tex2 = device.create_gpu_texture(
        GPUTextureOptions(
            width=64, height=64, texture_format=GPUTextureFormat.R8G8B8A8_UNORM, usage=GPUTextureUsage.SAMPLER
        )
    )
    sampler = device.create_gpu_sampler()
    vs = device.create_gpu_shader(
        GPUShaderOptions(code=b"vs", shader_format=GPUShaderFormat.DXIL, stage=GPUShaderStage.VERTEX)
    )
    fs = device.create_gpu_shader(
        GPUShaderOptions(code=b"fs", shader_format=GPUShaderFormat.DXIL, stage=GPUShaderStage.FRAGMENT)
    )
    gfx = device.create_gpu_graphics_pipeline(
        GPUGraphicsPipelineOptions(
            vertex_shader=vs,
            fragment_shader=fs,
            color_targets=(GPUColorTargetDescription(texture_format=GPUTextureFormat.R8G8B8A8_UNORM),),
        )
    )
    cs = device.create_gpu_compute_pipeline(
        GPUComputePipelineOptions(code=b"cs", shader_format=GPUShaderFormat.DXIL, threadcount_x=8)
    )
    vbuf = device.create_gpu_buffer(GPUBufferOptions(usage=GPUBufferUsage.VERTEX, size=24))
    ibuf = device.create_gpu_buffer(GPUBufferOptions(usage=GPUBufferUsage.INDEX, size=12))
    sbuf = device.create_gpu_buffer(
        GPUBufferOptions(usage=GPUBufferUsage.COMPUTE_STORAGE_READ | GPUBufferUsage.COMPUTE_STORAGE_WRITE, size=16)
    )
    up = device.create_gpu_transfer_buffer(GPUTransferBufferOptions(usage=GPUTransferBufferUsage.UPLOAD, size=16))
    down = device.create_gpu_transfer_buffer(GPUTransferBufferOptions(usage=GPUTransferBufferUsage.DOWNLOAD, size=16))

    command = device.create_gpu_command_buffer()
    with command.render_pass(GPUColorTargetOptions(target=GPUTarget.from_texture(color))) as rpass:
        with pytest.raises(RuntimeError, match="파이프라인"):
            rpass.draw(3)
        rpass.bind_pipeline(gfx)
        rpass.set_viewport(GPUViewport(0.0, 0.0, 64.0, 64.0))
        rpass.set_scissor(GPURect(0, 0, 64, 64))
        rpass.bind_vertex_buffers(0, ((vbuf, 0),))
        rpass.bind_index_buffer(ibuf)
        rpass.bind_fragment_samplers(0, ((tex2, sampler),))
        rpass.bind_vertex_storage_buffers(0, (sbuf,))
        rpass.bind_fragment_storage_buffers(0, (sbuf,))
        rpass.push_vertex_uniform_data(0, b"1234")
        rpass.push_fragment_uniform_data(0, b"5678")
        with pytest.raises(ValueError, match="양수"):
            rpass.draw(0)
        rpass.draw(3)
        rpass.draw_indexed(3)

    with command.compute_pass((GPUStorageBufferReadWriteBinding(buffer=sbuf),)) as cpass:
        with pytest.raises(RuntimeError, match="파이프라인"):
            cpass.dispatch(1)
        cpass.bind_pipeline(cs)
        cpass.bind_storage_buffers(0, (sbuf,))
        cpass.push_uniform_data(0, b"abcd")
        with pytest.raises(ValueError, match="양수"):
            cpass.dispatch(0)
        cpass.dispatch(2, 1, 1)

    with command.copy_pass() as xpass:
        with pytest.raises(ValueError, match="업로드용"):
            xpass.upload_buffer(GPUTransferBufferLocation(down), GPUBufferLocation(sbuf), 16)
        with pytest.raises(ValueError, match="다운로드용"):
            xpass.download_buffer(GPUBufferLocation(sbuf), GPUTransferBufferLocation(up), 16)
        with pytest.raises(ValueError, match="크기를 벗어났습니다"):
            xpass.upload_texture(GPUTextureTransferInfo(up), GPUTextureLocation(tex2), (128, 4, 1))
        xpass.upload_buffer(GPUTransferBufferLocation(up), GPUBufferLocation(sbuf), 16)
        xpass.download_buffer(GPUBufferLocation(sbuf), GPUTransferBufferLocation(down), 16)
        xpass.copy_buffer(GPUBufferLocation(sbuf), GPUBufferLocation(vbuf), 16)
        xpass.upload_texture(GPUTextureTransferInfo(up), GPUTextureLocation(tex2), (4, 4, 1))
        xpass.download_texture(GPUTextureLocation(tex2), GPUTextureTransferInfo(down), (4, 4, 1))
        xpass.copy_texture(GPUTextureLocation(tex2), GPUTextureLocation(color), (4, 4, 1))

    command.submit()

    for resource in (down, up, sbuf, ibuf, vbuf, cs, gfx, fs, vs, sampler, tex2, color):
        resource.release(device)
    device.release()


def test_pass_context_managers_close_on_normal_and_error_exit(mock_gpu_sdl: MockGPUSDL) -> None:
    """render_pass·compute_pass·copy_pass 컨텍스트 매니저의 자동 종료와 예외 시 정리를 검증합니다."""
    device: GPUDevice = GPUDevice.create()
    color = device.create_gpu_texture(
        GPUTextureOptions(
            width=32, height=32, texture_format=GPUTextureFormat.R8G8B8A8_UNORM, usage=GPUTextureUsage.COLOR_TARGET
        )
    )
    command: GPUCommandBuffer = device.create_gpu_command_buffer()

    with command.render_pass(GPUColorTargetOptions(target=GPUTarget.from_texture(color))) as rpass:
        assert command.has_active_pass
        assert not rpass.is_ended

    assert not command.has_active_pass
    assert rpass.is_ended

    with pytest.raises(RuntimeError, match="실패"), command.compute_pass() as cpass:
        assert command.has_active_pass
        raise RuntimeError("실패")

    assert not command.has_active_pass
    assert cpass.is_ended

    with command.copy_pass() as xpass:
        assert command.has_active_pass

    assert not command.has_active_pass
    assert xpass.is_ended

    command.submit()
    color.release(device)
    device.release()
