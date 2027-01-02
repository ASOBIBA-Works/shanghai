"""그래픽스 파이프라인 상태가 그리기 결과에 반영되는지 픽셀 단위로 검증합니다."""

from __future__ import annotations

import struct

import pytest

from shanghai.graphics.gpu import (
    GPUBlendFactor,
    GPUBuffer,
    GPUColorTargetBlendState,
    GPUCompareOp,
    GPUCullMode,
    GPUDepthStencilState,
    GPUFillMode,
    GPUFrontFace,
    GPUGraphicsPipeline,
    GPUGraphicsPipelineOptions,
    GPUIndexElementSize,
    GPUMesh,
    GPUPrimitiveTopology,
    GPURasterizerState,
    GPURenderPass,
    GPUShader,
    GPUShaderStage,
    GPUTextureFormat,
    GPUVertexAttribute,
    GPUVertexBufferDescription,
    GPUVertexElementFormat,
    GPUVertexInputRate,
)

from ...gpu_helpers import BLUE, CLEAR, GREEN, RED, GPUTester, Pixel, RenderCommands, RenderedImage

SHADER_WGSL: str = """
struct Out { @builtin(position) position: vec4f, @location(0) color: vec4f }
@vertex fn vs(@location(0) position: vec3f, @location(1) color: vec4f) -> Out {
    return Out(vec4f(position, 1.0), color);
}
@vertex fn vs_instanced(@location(0) p: vec3f, @location(1) color: vec4f, @location(2) offset: vec2f) -> Out {
    return Out(vec4f(p.xy + offset, p.z, 1.0), color);
}
@fragment fn fs(in: Out) -> @location(0) vec4f { return in.color; }
"""
VERTEX_BUFFERS: tuple[GPUVertexBufferDescription, ...] = (GPUVertexBufferDescription(0, 16),)
VERTEX_ATTRIBUTES: tuple[GPUVertexAttribute, ...] = (
    GPUVertexAttribute(0, 0, GPUVertexElementFormat.FLOAT3, 0),
    GPUVertexAttribute(1, 0, GPUVertexElementFormat.UBYTE4_NORM, 12),
)
TRIANGLE: tuple[tuple[float, float], ...] = ((-0.5, -0.5), (0.5, -0.5), (0.0, 0.5))
"""반시계 방향 삼각형의 정점 좌표."""

QUAD: tuple[tuple[float, float], ...] = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
QUAD_PIXELS: tuple[tuple[int, int], ...] = ((18, 18), (45, 18), (18, 45), (45, 45))
"""사각형의 네 모서리 안쪽 픽셀 좌표."""


def _vertices(points: tuple[tuple[float, float], ...], color: Pixel, z: float = 0.5) -> bytes:
    return b"".join(struct.pack("3f4B", x, y, z, *color) for x, y in points)


def _pipeline(
    gpu: GPUTester,
    *,
    topology: GPUPrimitiveTopology = GPUPrimitiveTopology.TRIANGLE_LIST,
    rasterizer: GPURasterizerState | None = None,
    blend: GPUColorTargetBlendState | None = None,
    depth: GPUDepthStencilState | None = None,
    depth_format: GPUTextureFormat | None = GPUTextureFormat.D32_FLOAT,
    strip_index_element_size: GPUIndexElementSize | None = None,
    vertex_buffers: tuple[GPUVertexBufferDescription, ...] = VERTEX_BUFFERS,
) -> GPUGraphicsPipeline:
    return gpu.pipeline(
        SHADER_WGSL,
        SHADER_WGSL,
        vertex_buffers=vertex_buffers,
        vertex_attributes=VERTEX_ATTRIBUTES,
        topology=topology,
        rasterizer=rasterizer or GPURasterizerState(),
        blend=blend,
        depth=depth,
        depth_format=depth_format,
        strip_index_element_size=strip_index_element_size,
    )


def _draw(pipeline: GPUGraphicsPipeline, *buffers: GPUBuffer, vertex_count: int = 3) -> RenderCommands:
    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        for buffer in buffers:
            render_pass.bind_vertex_buffers(0, [(buffer, 0)])
            render_pass.draw(vertex_count)

    return record


def _draw_indexed(pipeline: GPUGraphicsPipeline, mesh: GPUMesh) -> RenderCommands:
    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.bind_vertex_buffers(0, [(mesh.vertex_buffer, 0)])
        render_pass.bind_index_buffer(mesh.index_buffer, mesh.index_element_size)
        render_pass.draw_indexed(mesh.index_count)

    return record


def _draw_depth(gpu: GPUTester, *commands: RenderCommands) -> Pixel:
    def record(render_pass: GPURenderPass) -> None:
        for command in commands:
            command(render_pass)

    return gpu.render(record, with_depth=True).center


def test_triangle_position_and_orientation(gpu: GPUTester) -> None:
    """삼각형이 +Y가 위쪽인 좌표계로 그려지는지 검증합니다."""
    image: RenderedImage = gpu.render(_draw(_pipeline(gpu), gpu.buffer(_vertices(TRIANGLE, RED))), with_depth=True)
    assert image.center == RED
    assert image.pixel(32, 45) == RED
    assert image.pixel(20, 44) == RED
    assert image.pixel(20, 20) == CLEAR
    assert image.pixel(32, 10) == CLEAR
    assert image.pixel(2, 2) == CLEAR


@pytest.mark.parametrize(
    ("rasterizer", "front_pixel", "back_pixel"),
    [
        (GPURasterizerState(), RED, CLEAR),
        (GPURasterizerState(front_face=GPUFrontFace.CLOCKWISE), CLEAR, RED),
        (GPURasterizerState(cull_mode=GPUCullMode.NONE), RED, RED),
    ],
    ids=["back-culling", "clockwise-front", "no-culling"],
)
def test_culling(gpu: GPUTester, rasterizer: GPURasterizerState, front_pixel: Pixel, back_pixel: Pixel) -> None:
    """앞면 방향과 제거 모드가 반시계·시계 방향 삼각형에 적용되는지 검증합니다."""
    pipeline: GPUGraphicsPipeline = _pipeline(gpu, rasterizer=rasterizer)
    front: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, RED))
    back: GPUBuffer = gpu.buffer(_vertices(TRIANGLE[::-1], RED))
    assert gpu.render(_draw(pipeline, front), with_depth=True).center == front_pixel
    assert gpu.render(_draw(pipeline, back), with_depth=True).center == back_pixel


@pytest.mark.parametrize(
    ("element_size", "code"), [(GPUIndexElementSize.UINT16, "H"), (GPUIndexElementSize.UINT32, "I")]
)
def test_indexed_draw(gpu: GPUTester, element_size: GPUIndexElementSize, code: str) -> None:
    """인덱스 크기별로 사각형 전체가 그려지는지 검증합니다."""
    indices: bytes = struct.pack(f"6{code}", 0, 1, 2, 0, 2, 3)
    mesh: GPUMesh = gpu.device.create_gpu_mesh(_vertices(QUAD, GREEN), 16, indices, element_size)
    image: RenderedImage = gpu.render(_draw_indexed(_pipeline(gpu), mesh), with_depth=True)
    assert all(image.pixel(x, y) == GREEN for x, y in QUAD_PIXELS)
    assert image.pixel(10, 10) == CLEAR


def test_triangle_strip(gpu: GPUTester) -> None:
    """띠 도형의 정점·인덱스 그리기와 인덱스 크기 지정 의무를 검증합니다."""
    strip: GPUPrimitiveTopology = GPUPrimitiveTopology.TRIANGLE_STRIP
    size: GPUIndexElementSize = GPUIndexElementSize.UINT16
    mesh: GPUMesh = gpu.device.create_gpu_mesh(_vertices(QUAD, GREEN), 16, struct.pack("4H", 0, 1, 3, 2), size)
    indexed: GPUGraphicsPipeline = _pipeline(gpu, topology=strip, strip_index_element_size=size)
    plain: GPUGraphicsPipeline = _pipeline(gpu, topology=strip)
    vertices: GPUBuffer = gpu.buffer(_vertices((QUAD[0], QUAD[1], QUAD[3], QUAD[2]), GREEN))

    image: RenderedImage = gpu.render(_draw_indexed(indexed, mesh), with_depth=True)
    assert all(image.pixel(x, y) == GREEN for x, y in QUAD_PIXELS)
    assert gpu.render(_draw(plain, vertices, vertex_count=4), with_depth=True).center == GREEN
    with pytest.raises(RuntimeError):
        gpu.render(_draw_indexed(plain, mesh), with_depth=True)


def test_depth_state(gpu: GPUTester) -> None:
    """깊이 비교·쓰기·바이어스 설정이 겹친 삼각형에 적용되는지 검증합니다."""
    front: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, RED, 0.2))
    back: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, GREEN, 0.8))
    same: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, BLUE, 0.2))
    default: GPUGraphicsPipeline = _pipeline(gpu)
    disabled: GPUGraphicsPipeline = _pipeline(gpu, depth=GPUDepthStencilState(enable_depth_test=False))
    read_only: GPUGraphicsPipeline = _pipeline(gpu, depth=GPUDepthStencilState(enable_depth_write=False))
    greater: GPUGraphicsPipeline = _pipeline(gpu, depth=GPUDepthStencilState(compare_op=GPUCompareOp.GREATER))
    biased: GPUGraphicsPipeline = _pipeline(
        gpu, rasterizer=GPURasterizerState(enable_depth_bias=True, depth_bias_constant_factor=-1000)
    )

    assert _draw_depth(gpu, _draw(default, front, back)) == RED
    assert _draw_depth(gpu, _draw(default, back, front)) == RED
    assert _draw_depth(gpu, _draw(disabled, front, back)) == GREEN
    # 깊이 테스트를 끄면 깊이도 기록하지 않으므로 뒤쪽 삼각형이 통과해야 합니다.
    assert _draw_depth(gpu, _draw(disabled, front), _draw(default, back)) == GREEN
    assert _draw_depth(gpu, _draw(read_only, front, back)) == GREEN
    assert _draw_depth(gpu, _draw(greater, front)) == CLEAR
    assert _draw_depth(gpu, _draw(default, front), _draw(default, same)) == RED
    assert _draw_depth(gpu, _draw(default, front), _draw(biased, same)) == BLUE


def test_alpha_blending_without_depth(gpu: GPUTester) -> None:
    """깊이 타깃 없이 알파 블렌딩한 색을 검증합니다."""
    alpha: GPUColorTargetBlendState = GPUColorTargetBlendState(
        True, GPUBlendFactor.SRC_ALPHA, GPUBlendFactor.ONE_MINUS_SRC_ALPHA
    )
    opaque: GPUGraphicsPipeline = _pipeline(gpu, depth_format=None)
    blended: GPUGraphicsPipeline = _pipeline(gpu, blend=alpha, depth_format=None)
    base: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, BLUE))
    overlay: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, (255, 0, 0, 128)))
    pixel: Pixel = gpu.render(_draw(opaque, base), _draw(blended, overlay)).center
    assert pixel == pytest.approx((128, 0, 127, 128), abs=1)


def test_instancing_with_unordered_buffer_slots(gpu: GPUTester) -> None:
    """버퍼 설명을 슬롯 순서와 다르게 나열해도 인스턴스 속성이 연결되는지 검증합니다."""
    pipeline: GPUGraphicsPipeline = gpu.pipeline(
        SHADER_WGSL,
        gpu.shader(SHADER_WGSL, GPUShaderStage.VERTEX, "vs_instanced"),
        vertex_buffers=(GPUVertexBufferDescription(1, 8, GPUVertexInputRate.INSTANCE), *VERTEX_BUFFERS),
        vertex_attributes=(*VERTEX_ATTRIBUTES, GPUVertexAttribute(2, 1, GPUVertexElementFormat.FLOAT2, 0)),
    )
    triangle: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, RED))
    offsets: GPUBuffer = gpu.buffer(struct.pack("4f", -0.5, 0.0, 0.5, 0.0))

    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.bind_vertex_buffers(0, [(triangle, 0), (offsets, 0)])
        render_pass.draw(3, instance_count=2)

    image: RenderedImage = gpu.render(record)
    assert image.pixel(16, 40) == RED
    assert image.pixel(48, 40) == RED
    assert image.pixel(32, 20) == CLEAR


def test_wireframe(gpu: GPUTester) -> None:
    """와이어프레임 모드에서 삼각형의 외곽선만 그려지는지 검증합니다."""
    if "polygon-mode-line" not in gpu.device._native_device.features:
        pytest.skip("와이어프레임을 지원하지 않는 장치입니다.")

    pipeline: GPUGraphicsPipeline = _pipeline(gpu, rasterizer=GPURasterizerState(fill_mode=GPUFillMode.LINE))
    image: RenderedImage = gpu.render(_draw(pipeline, gpu.buffer(_vertices(TRIANGLE, RED))), with_depth=True)
    assert image.pixel(32, 36) == CLEAR
    assert RED in image


@pytest.mark.parametrize(
    "topology", [GPUPrimitiveTopology.LINE_LIST, GPUPrimitiveTopology.LINE_STRIP, GPUPrimitiveTopology.POINT_LIST]
)
def test_line_and_point_topologies(gpu: GPUTester, topology: GPUPrimitiveTopology) -> None:
    """선과 점 도형이 그려지는지 검증합니다."""
    vertices: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, RED))
    assert RED in gpu.render(_draw(_pipeline(gpu, topology=topology), vertices, vertex_count=2), with_depth=True)


def test_resources_can_be_released_after_use(gpu: GPUTester) -> None:
    """파이프라인 생성 뒤의 셰이더와 기록 뒤의 파이프라인을 해제할 수 있는지 검증합니다."""
    vertex: GPUShader = gpu.shader(SHADER_WGSL, GPUShaderStage.VERTEX)
    fragment: GPUShader = gpu.shader(SHADER_WGSL, GPUShaderStage.FRAGMENT)
    pipeline: GPUGraphicsPipeline = gpu.pipeline(
        fragment, vertex, vertex_buffers=VERTEX_BUFFERS, vertex_attributes=VERTEX_ATTRIBUTES
    )
    vertex.release(gpu.device)
    fragment.release(gpu.device)
    vertices: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, RED))

    def record(render_pass: GPURenderPass) -> None:
        _draw(pipeline, vertices)(render_pass)
        pipeline.release(gpu.device)

    assert gpu.render(record).center == RED
    assert not pipeline.is_valid
    with pytest.raises(RuntimeError, match="해제"):
        gpu.render(_draw(pipeline, vertices))
    with pytest.raises(RuntimeError, match="해제"):
        gpu.pipeline(fragment, vertex)


def test_shader_and_pipeline_options_are_validated(gpu: GPUTester) -> None:
    """잘못된 셰이더와 파이프라인 옵션을 거부하는지 검증합니다."""
    vertex: GPUShader = gpu.shader(SHADER_WGSL, GPUShaderStage.VERTEX)
    fragment: GPUShader = gpu.shader(SHADER_WGSL, GPUShaderStage.FRAGMENT)
    with pytest.raises(RuntimeError, match="셰이더 생성"):
        gpu.shader("@vertex fn vs( {", GPUShaderStage.VERTEX)
    with pytest.raises(ValueError, match="비어"):
        gpu.shader(" \n", GPUShaderStage.VERTEX)
    with pytest.raises(RuntimeError, match="파이프라인 생성"):
        gpu.pipeline(fragment, gpu.shader(SHADER_WGSL, GPUShaderStage.VERTEX, "missing"))
    with pytest.raises(ValueError, match="VERTEX"):
        gpu.pipeline(vertex, fragment)
    with pytest.raises(ValueError, match="하나 이상"):
        gpu.device.create_gpu_graphics_pipeline(GPUGraphicsPipelineOptions(vertex, fragment, ()))
    with pytest.raises(ValueError, match="깊이 픽셀 형식"):
        _pipeline(gpu, depth_format=GPUTextureFormat.R8G8B8A8_UNORM)
    with pytest.raises(ValueError, match="연속"):
        _pipeline(gpu, vertex_buffers=(GPUVertexBufferDescription(1, 16),))
    with pytest.raises(ValueError, match="정의되지 않은"):
        _pipeline(gpu, vertex_buffers=())
    with pytest.raises(ValueError, match="띠 형태"):
        _pipeline(gpu, strip_index_element_size=GPUIndexElementSize.UINT16)
    with pytest.raises(ValueError, match="깊이 클리핑"):
        _pipeline(gpu, rasterizer=GPURasterizerState(enable_depth_clip=False))
    with pytest.raises(ValueError, match="스텐실"):
        _pipeline(gpu, depth=GPUDepthStencilState(enable_stencil_test=True))


def test_draw_errors_do_not_break_following_frames(gpu: GPUTester) -> None:
    """그리기 오류를 알린 뒤에도 다음 명령 버퍼가 정상 동작하는지 검증합니다."""
    vertices: GPUBuffer = gpu.buffer(_vertices(TRIANGLE, RED))
    without_depth: GPUGraphicsPipeline = _pipeline(gpu, depth_format=None)
    with pytest.raises(RuntimeError):
        gpu.render(_draw(without_depth, vertices), with_depth=True)
    with pytest.raises(RuntimeError, match="파이프라인"):
        gpu.render(lambda render_pass: render_pass.draw(3))
    with pytest.raises(ValueError, match="양수"):
        gpu.render(_draw(without_depth, vertices, vertex_count=0))

    assert gpu.render(_draw(without_depth, vertices)).center == RED
