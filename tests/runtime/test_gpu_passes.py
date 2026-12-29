"""명령 버퍼의 패스 수명, 컴퓨트 디스패치, 펜스 동작을 실제 GPU 장치로 검증합니다."""

from __future__ import annotations

import struct

import pytest

from anaheim.graphics import (
    GPUBuffer,
    GPUBufferUsage,
    GPUColorTargetOptions,
    GPUCommandBuffer,
    GPUComputePipeline,
    GPUComputePipelineOptions,
    GPUDepthStencilTargetOptions,
    GPUFence,
    GPUGraphicsPipeline,
    GPUIndexElementSize,
    GPURect,
    GPURenderPass,
    GPUTarget,
    GPUTextureFormat,
    GPUTextureUsage,
    GPUViewport,
)

from .gpu_helpers import CLEAR, RED, GPUTester, RenderedImage

SCALE_WGSL: str = """
struct Params { scale: u32, bias: u32 }
@group(0) @binding(32) var<storage, read> source: array<u32>;
@group(1) @binding(0) var<storage, read_write> result: array<u32>;
@group(1) @binding(1) var<storage, read_write> invocations: array<atomic<u32>>;
@group(2) @binding(0) var<uniform> params: Params;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
    result[id.x] = source[id.x] * params.scale + params.bias;
    atomicAdd(&invocations[0], 1u);
}
"""
HEAVY_WGSL: str = """
@group(1) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
    var x = id.x;
    for (var i = 0u; i < 2000u; i++) { x = x * 1664525u + 1013904223u; }
    data[id.x % 64u] = x;
}
"""


def _color_target(gpu: GPUTester) -> GPUColorTargetOptions:
    return GPUColorTargetOptions(GPUTarget.from_texture(gpu.color))


def test_only_one_pass_can_be_active(gpu: GPUTester) -> None:
    """활성 패스가 있는 동안 다른 패스와 제출을 거부하고 종료된 패스의 사용을 막는지 검증합니다."""
    command: GPUCommandBuffer = gpu.device.create_gpu_command_buffer()
    with command.render_pass(_color_target(gpu)) as render_pass:
        with pytest.raises(RuntimeError, match="진행 중인 GPU 패스"), command.copy_pass():
            pass
        with pytest.raises(RuntimeError, match="진행 중인 GPU 패스"):
            command.submit()

    with pytest.raises(RuntimeError, match="이미 종료"):
        render_pass.set_scissor(GPURect(0, 0, 10, 10))

    command.submit()
    assert not command.is_valid
    with pytest.raises(RuntimeError, match="이미 제출"):
        command.submit()


def test_depth_target_is_validated(gpu: GPUTester) -> None:
    """크기나 형식이 맞지 않는 깊이 타깃을 거부하는지 검증합니다."""
    small_depth: GPUTarget = GPUTarget.from_texture(
        gpu.texture(32, 32, GPUTextureFormat.D32_FLOAT, GPUTextureUsage.DEPTH_STENCIL_TARGET)
    )
    color: GPUColorTargetOptions = _color_target(gpu)
    command: GPUCommandBuffer = gpu.device.create_gpu_command_buffer()
    with (
        pytest.raises(ValueError, match="픽셀 크기"),
        command.render_pass(color, GPUDepthStencilTargetOptions(small_depth)),
    ):
        pass
    with (
        pytest.raises(ValueError, match="깊이 픽셀 형식"),
        command.render_pass(color, GPUDepthStencilTargetOptions(color.target)),
    ):
        pass

    assert not command.has_active_pass
    command.cancel()


def test_pass_context_managers_close_on_normal_and_error_exit(gpu: GPUTester) -> None:
    """정상 종료와 예외 발생 시 모두 패스가 닫히는지 검증합니다."""
    command: GPUCommandBuffer = gpu.device.create_gpu_command_buffer()
    with command.render_pass(_color_target(gpu)) as render_pass:
        assert command.has_active_pass
        assert command.active_render_pass is render_pass
        assert command.active_compute_pass is None and command.active_copy_pass is None
        assert command.display is None
        assert render_pass.depth_target is None
        assert not render_pass.is_ended

    assert not command.has_active_pass
    assert render_pass.is_ended

    with pytest.raises(RuntimeError, match="실패"), command.compute_pass() as compute_pass:
        assert command.active_compute_pass is command._active_pass
        assert command.active_render_pass is None
        raise RuntimeError("실패")

    assert not command.has_active_pass
    assert compute_pass.is_ended

    with command.copy_pass() as copy_pass:
        assert command.active_copy_pass is copy_pass

    assert not command.has_active_pass
    assert copy_pass.is_ended
    command.submit()


def test_viewport_and_scissor(gpu: GPUTester) -> None:
    """뷰포트와 가위 영역이 겹친 부분에만 그려지는지 검증합니다."""
    pipeline: GPUGraphicsPipeline = gpu.pipeline("@fragment fn fs() -> @location(0) vec4f { return vec4f(1,0,0,1); }")

    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.set_viewport(GPUViewport(0.0, 0.0, 32.0, 64.0))
        render_pass.set_scissor(GPURect(0, 0, 64, 16))
        render_pass.draw(3)

    image: RenderedImage = gpu.render(record)
    assert image.pixel(10, 8) == RED
    assert image.pixel(40, 8) == CLEAR
    assert image.pixel(10, 40) == CLEAR


def test_index_buffer_offset_must_be_aligned(gpu: GPUTester) -> None:
    """인덱스 크기의 배수가 아닌 오프셋을 거부하는지 검증합니다."""
    buffer: GPUBuffer = gpu.buffer(bytes(8), GPUBufferUsage.INDEX)

    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_index_buffer(buffer, GPUIndexElementSize.UINT16, offset=2)
        with pytest.raises(ValueError, match="배수"):
            render_pass.bind_index_buffer(buffer, GPUIndexElementSize.UINT16, offset=1)

    gpu.render(record)


def test_compute_dispatch_with_changing_uniforms(gpu: GPUTester) -> None:
    """디스패치마다 바꾼 유니폼과 저장 버퍼 결과, 리소스 누락 검출을 검증합니다."""
    values: range = range(64)
    source: GPUBuffer = gpu.buffer(struct.pack("64I", *values), GPUBufferUsage.COMPUTE_STORAGE_READ)
    result: GPUBuffer = gpu.buffer(bytes(256), GPUBufferUsage.COMPUTE_STORAGE_WRITE)
    invocations: GPUBuffer = gpu.buffer(bytes(4), GPUBufferUsage.COMPUTE_STORAGE_WRITE)
    pipeline: GPUComputePipeline = gpu.device.create_gpu_compute_pipeline(GPUComputePipelineOptions(SCALE_WGSL))
    command: GPUCommandBuffer = gpu.device.create_gpu_command_buffer()
    with command.compute_pass([result, invocations]) as compute_pass:
        with pytest.raises(RuntimeError, match="파이프라인"):
            compute_pass.dispatch(1)

        compute_pass.bind_pipeline(pipeline)
        with pytest.raises(RuntimeError, match="저장 버퍼 슬롯 0"):
            compute_pass.dispatch(1)

        compute_pass.bind_storage_buffers(0, [source])
        compute_pass.push_uniform_data(0, struct.pack("2I", 2, 0))
        compute_pass.dispatch(8)
        compute_pass.push_uniform_data(0, struct.pack("2I", 3, 5))
        compute_pass.dispatch(4)
        with pytest.raises(ValueError, match="양수"):
            compute_pass.dispatch(0)

    command.submit()
    expected: list[int] = [value * 3 + 5 if value < 32 else value * 2 for value in values]
    assert list(struct.unpack("64I", gpu.read_buffer(result))) == expected
    assert struct.unpack("I", gpu.read_buffer(invocations)) == (96,)
    with pytest.raises(RuntimeError, match="이미 종료"):
        compute_pass.push_uniform_data(0, b"1234")


def test_compute_pipeline_source_is_validated(gpu: GPUTester) -> None:
    """빈 소스와 문법 오류가 있는 컴퓨트 셰이더를 거부하는지 검증합니다."""
    with pytest.raises(ValueError, match="비어"):
        gpu.device.create_gpu_compute_pipeline(GPUComputePipelineOptions(""))
    with pytest.raises(RuntimeError, match="셰이더 생성"):
        gpu.device.create_gpu_compute_pipeline(GPUComputePipelineOptions("fn {"))


def test_fences_complete_after_waiting(gpu: GPUTester) -> None:
    """하나 이상 대기, 전체 대기와 해제된 펜스의 사용 거부를 검증합니다."""
    buffer: GPUBuffer = gpu.buffer(bytes(256), GPUBufferUsage.COMPUTE_STORAGE_WRITE)
    pipeline: GPUComputePipeline = gpu.device.create_gpu_compute_pipeline(GPUComputePipelineOptions(HEAVY_WGSL))
    fences: list[GPUFence] = []
    for _ in range(3):
        command: GPUCommandBuffer = gpu.device.create_gpu_command_buffer()
        with command.compute_pass([buffer]) as compute_pass:
            compute_pass.bind_pipeline(pipeline)
            compute_pass.dispatch(20000)

        fences.append(command.submit_and_acquire_fence())

    gpu.device.wait_for_fences(fences, wait_all=False)
    assert any(fence.is_completed(gpu.device) for fence in fences)
    gpu.device.wait_for_fences(fences)
    assert all(fence.is_completed(gpu.device) for fence in fences)

    fences[0].wait(gpu.device)
    fences[0].release(gpu.device)
    assert not fences[0].is_valid
    with pytest.raises(RuntimeError, match="해제"):
        fences[0].wait(gpu.device)
