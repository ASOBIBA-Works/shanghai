"""WGSL 리소스 선언 해석과 바인딩한 리소스의 셰이더 전달을 검증합니다."""

from __future__ import annotations

import struct

import pytest

from shanghai.graphics.gpu import (
    GPUBuffer,
    GPUBufferUsage,
    GPUColorTargetOptions,
    GPUCommandBuffer,
    GPUDepthStencilTargetOptions,
    GPUFilter,
    GPUGraphicsPipeline,
    GPUPrimitiveTopology,
    GPURenderPass,
    GPUSampler,
    GPUSamplerAddressMode,
    GPUSamplerOptions,
    GPUStoreOp,
    GPUTarget,
    GPUTexture,
    GPUTextureFormat,
    GPUTextureLocation,
    GPUTextureType,
    GPUTextureUsage,
)
from shanghai.graphics.gpu._shader_binding import (
    COMPUTE_BINDING_RULES,
    FRAGMENT_BINDING_RULES,
    GPUShaderBinding,
    GPUShaderBindingKind,
    parse_shader_bindings,
)

from ...gpu_helpers import BLUE, GREEN, RED, TARGET_SIZE, GPUTester, Pixel, RenderCommands, RenderedImage

RECT_VERTEX_WGSL: str = """
struct Item { rect: vec4f }
@group(1) @binding(0) var<uniform> item: Item; // 화면 사각형
@group(1) @binding(2) var<uniform> shift: vec2f;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32(i & 1u), f32(i >> 1u));
    return vec4f(item.rect.xy + corner * item.rect.zw + shift, 0.5, 1.0);
}
"""
COLOR_FRAGMENT_WGSL: str = """
@group(3) @binding(1) var<uniform> color: vec4f;
@fragment fn fs() -> @location(0) vec4f { return color; }
"""
TEXTURED_FRAGMENT_WGSL: str = """
@group(2) @binding(0) var first: texture_2d<f32>;
@group(2) @binding(1) var first_sampler: sampler;
@group(2) @binding(2) var second: texture_2d<f32>;
@group(2) @binding(3) var second_sampler: sampler;
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return textureSample(first, first_sampler, p.xy / 32.0) * textureSample(second, second_sampler, vec2f(0.5));
}
"""


@pytest.fixture(scope="module")
def rect_pipeline(gpu: GPUTester) -> GPUGraphicsPipeline:
    """유니폼으로 위치와 색을 받는 사각형 파이프라인을 제공합니다."""
    return gpu.pipeline(COLOR_FRAGMENT_WGSL, RECT_VERTEX_WGSL, topology=GPUPrimitiveTopology.TRIANGLE_STRIP)


@pytest.fixture(scope="module")
def nearest_sampler(gpu: GPUTester) -> GPUSampler:
    """가로 반복, 세로 거울 반복으로 설정한 최근접 샘플러를 제공합니다."""
    return gpu.device.create_gpu_sampler(
        GPUSamplerOptions(
            GPUFilter.NEAREST,
            GPUFilter.NEAREST,
            address_mode_u=GPUSamplerAddressMode.REPEAT,
            address_mode_v=GPUSamplerAddressMode.MIRRORED_REPEAT,
        )
    )


def _push_color(render_pass: GPURenderPass, color: Pixel) -> None:
    render_pass.push_fragment_uniform_data(1, struct.pack("4f", *(channel / 255 for channel in color)))


def _fill(pipeline: GPUGraphicsPipeline, color: Pixel) -> RenderCommands:
    def record(render_pass: GPURenderPass) -> None:
        # 유니폼은 파이프라인보다 먼저 전달해도 유지되어야 합니다.
        render_pass.push_vertex_uniform_data(0, struct.pack("4f", -1, -1, 2, 2))
        render_pass.push_vertex_uniform_data(2, struct.pack("2f", 0, 0))
        _push_color(render_pass, color)
        render_pass.bind_pipeline(pipeline)
        render_pass.draw(4)

    return record


def _solid_texture(gpu: GPUTester, color: Pixel) -> GPUTexture:
    texture: GPUTexture = gpu.texture(1, 1)
    gpu.upload(GPUTextureLocation(texture), bytes(color), (1, 1, 1))
    return texture


def test_parse_accepts_comments_aliases_and_attribute_order() -> None:
    """주석, 별칭, 속성 순서, 16진수 번호와 다른 단계의 선언을 해석하는지 검증합니다."""
    code: str = """
    /* @group(9) /* 중첩 */ */
    alias Tex = texture_2d_array<u32>;
    @binding(0) @group(2)
    var image : Tex;
    @group(2) @binding(1) var image_sampler: sampler;
    @group(2) @binding(0x21) var<storage> items: array<vec4f>; // @group(8)
    @group(1) @binding(0) var<uniform> other_stage: vec4f;
    @fragment fn fs() { _ = image; _ = image_sampler; _ = items[0]; _ = other_stage; }
    """
    assert parse_shader_bindings(code, FRAGMENT_BINDING_RULES, "fs") == (
        GPUShaderBinding(2, 0, GPUShaderBindingKind.TEXTURE, "uint", "2d-array"),
        GPUShaderBinding(2, 1, GPUShaderBindingKind.SAMPLER),
        GPUShaderBinding(2, 33, GPUShaderBindingKind.READ_ONLY_STORAGE),
    )


def test_parse_separates_compute_storage_access() -> None:
    """컴퓨트 저장 버퍼를 읽기 전용과 읽기/쓰기로 구분하는지 검증합니다."""
    code: str = """
    @group(0) @binding(32) var<storage, read> source: array<u32>;
    @group(1) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn main() { result[0] = source[0]; }
    """
    bindings: tuple[GPUShaderBinding, ...] = parse_shader_bindings(code, COMPUTE_BINDING_RULES, "main")
    assert [binding.kind for binding in bindings] == [
        GPUShaderBindingKind.READ_ONLY_STORAGE,
        GPUShaderBindingKind.STORAGE,
    ]


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ("@group(2) @binding(1) var t: texture_2d<f32>;", "배치 규칙"),
        ("@group(2) @binding(0) var<uniform> t: vec4f;", "배치 규칙"),
        ("const G = 2;\n@group(G) @binding(0) var t: texture_2d<f32>;", "정수 리터럴"),
        ("@group(2) @binding(0) var t: texture_multisampled_2d<f32>;", "지원하지 않습니다"),
        ("@group(4) @binding(0) var t: texture_2d<f32>;", "4보다 작아야"),
    ],
    ids=["texture-on-odd-binding", "uniform-in-resource-group", "constant-group", "multisampled", "group-range"],
)
def test_parse_rejects_invalid_declarations(declaration: str, message: str) -> None:
    """배치 규칙에 어긋나거나 해석할 수 없는 선언을 거부하는지 검증합니다."""
    with pytest.raises(ValueError, match=message):
        parse_shader_bindings(f"{declaration}\n@fragment fn fs() {{ _ = t; }}", FRAGMENT_BINDING_RULES, "fs")


def test_parse_only_includes_resources_used_by_entry_point() -> None:
    """호출한 함수의 리소스는 포함하고 다른 진입점의 리소스와 멤버 이름은 제외하는지 검증합니다."""
    code: str = """
    struct Item { unused: vec4f }
    @group(3) @binding(0) var<uniform> direct: Item;
    @group(3) @binding(1) var<uniform> nested: vec4f;
    @group(3) @binding(2) var<uniform> unused: vec4f;
    @group(2) @binding(0) var other: texture_multisampled_2d<f32>;
    @fragment fn fs() -> @location(0) vec4f { if (true) { return outer(); } return direct.unused; }
    fn outer() -> vec4f { return inner() * 2.0; }
    fn inner() -> vec4f { return nested; }
    @fragment fn fs_other() -> @location(0) vec4f { return unused + textureLoad(other, vec2i(0), 0); }
    """
    bindings: tuple[GPUShaderBinding, ...] = parse_shader_bindings(code, FRAGMENT_BINDING_RULES, "fs")
    assert [(binding.group, binding.binding) for binding in bindings] == [(3, 0), (3, 1)]


@pytest.mark.parametrize(
    "access",
    ["item.unused", "item . unused", "item. unused", "item .unused", "item.\n    unused", "item./* 주석 */unused"],
    ids=["compact", "spaced", "space-after", "space-before", "newline", "comment"],
)
def test_member_names_are_not_resource_uses(access: str) -> None:
    """멤버 접근의 공백과 줄바꿈에 관계없이 멤버 이름을 리소스 사용으로 보지 않는지 검증합니다."""
    code: str = f"""
    struct Item {{ unused: vec4f }}
    @group(3) @binding(0) var<uniform> item: Item;
    @group(3) @binding(1) var<uniform> unused: vec4f;
    @fragment fn fs() -> @location(0) vec4f {{ return {access}; }}
    """
    bindings: tuple[GPUShaderBinding, ...] = parse_shader_bindings(code, FRAGMENT_BINDING_RULES, "fs")
    assert [binding.binding for binding in bindings] == [0]


def test_entry_points_can_share_binding_numbers() -> None:
    """서로 다른 진입점이 같은 위치에 다른 리소스를 선언할 수 있는지 검증합니다."""
    code: str = """
    @group(2) @binding(0) var color: texture_2d<f32>;
    @group(2) @binding(0) var depth: texture_depth_2d;
    @fragment fn fs_color() { _ = color; }
    @fragment fn fs_depth() { _ = depth; }
    @fragment fn fs_both() { _ = color; _ = depth; }
    """
    (color,) = parse_shader_bindings(code, FRAGMENT_BINDING_RULES, "fs_color")
    (depth,) = parse_shader_bindings(code, FRAGMENT_BINDING_RULES, "fs_depth")
    assert (color.sample_type, depth.sample_type) == ("float", "depth")
    with pytest.raises(ValueError, match="서로 다른 리소스"):
        parse_shader_bindings(code, FRAGMENT_BINDING_RULES, "fs_both")


def test_unused_declarations_do_not_need_binding(gpu: GPUTester) -> None:
    """진입점이 쓰지 않는 유니폼과 텍스처를 바인딩하지 않고 그릴 수 있는지 검증합니다."""
    pipeline: GPUGraphicsPipeline = gpu.pipeline("""
        @group(3) @binding(0) var<uniform> tint: vec4f;
        @group(3) @binding(1) var<uniform> unused_tint: vec4f;
        @group(2) @binding(0) var unused_texture: texture_2d<f32>;
        fn load_tint() -> vec4f { return tint; }
        @fragment fn fs() -> @location(0) vec4f { return load_tint(); }
        @fragment fn fs_other() -> @location(0) vec4f {
            return unused_tint * textureLoad(unused_texture, vec2i(0), 0);
        }
    """)

    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.push_fragment_uniform_data(0, struct.pack("4f", 0, 1, 0, 1))
        render_pass.draw(3)

    assert gpu.render(record).center == GREEN


def test_uniforms_can_change_for_every_draw(gpu: GPUTester, rect_pipeline: GPUGraphicsPipeline) -> None:
    """그리기마다 바꾼 유니폼이 각각 반영되고 메모리 구획이 재사용되는지 검증합니다."""
    cells: int = 32
    colors: list[Pixel] = [(x * 8, y * 8, 255 - x * 4, 255) for y in range(cells) for x in range(cells)]

    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(rect_pipeline)
        render_pass.push_vertex_uniform_data(2, struct.pack("2f", 0, 0))
        for index, color in enumerate(colors):
            x, y = index % cells, index // cells
            rect: bytes = struct.pack("4f", -1 + x * 2 / cells, 1 - (y + 1) * 2 / cells, 2 / cells, 2 / cells)
            render_pass.push_vertex_uniform_data(0, rect)
            _push_color(render_pass, color)
            render_pass.draw(4)

    image: RenderedImage = gpu.render(record)
    chunk_count: int = len(gpu.device._binding_pool._chunks)
    assert [image.pixel(x * 2, y * 2) for y in range(cells) for x in range(cells)] == colors

    gpu.render(record)
    assert len(gpu.device._binding_pool._chunks) == chunk_count
    assert len(gpu.device._binding_pool._free_chunks) == chunk_count


def test_uniforms_persist_across_passes(gpu: GPUTester, rect_pipeline: GPUGraphicsPipeline) -> None:
    """같은 명령 버퍼의 다음 패스에서 이전 유니폼이 유지되는지 검증합니다."""

    def recolor(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(rect_pipeline)
        _push_color(render_pass, BLUE)
        render_pass.draw(4)

    assert gpu.render(_fill(rect_pipeline, GREEN), recolor).center == BLUE


def test_uniforms_are_isolated_between_command_buffers(gpu: GPUTester, rect_pipeline: GPUGraphicsPipeline) -> None:
    """동시에 기록하고 역순으로 제출한 명령 버퍼의 유니폼이 섞이지 않는지 검증합니다."""
    recorded: list[tuple[GPUCommandBuffer, GPUTexture, Pixel]] = [
        (gpu.device.create_gpu_command_buffer(), gpu.texture(4, 4, usage=GPUTextureUsage.COLOR_TARGET), color)
        for color in (RED, GREEN)
    ]
    for command, texture, color in recorded:
        with command.begin_render_pass(GPUColorTargetOptions(GPUTarget.from_texture(texture))) as render_pass:
            _fill(rect_pipeline, color)(render_pass)

    for command, _, _ in reversed(recorded):
        command.submit()

    for _, texture, color in recorded:
        assert gpu.download(GPUTextureLocation(texture), (1, 1, 1)) == bytes(color)


def test_uniform_errors(gpu: GPUTester, rect_pipeline: GPUGraphicsPipeline) -> None:
    """누락되거나 잘못된 유니폼을 거부하고 이후 그리기가 정상인지 검증합니다."""

    def without_uniforms(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(rect_pipeline)
        render_pass.draw(4)

    with pytest.raises(RuntimeError, match="유니폼 슬롯 0"):
        gpu.render(without_uniforms)
    with pytest.raises(ValueError, match="슬롯 번호"):
        gpu.render(lambda render_pass: render_pass.push_vertex_uniform_data(4, b"1234"))
    with pytest.raises(ValueError, match="비어"):
        gpu.render(lambda render_pass: render_pass.push_vertex_uniform_data(0, b""))
    with pytest.raises(ValueError, match="65536"):
        gpu.render(lambda render_pass: render_pass.push_vertex_uniform_data(0, bytes(65537)))

    assert gpu.render(_fill(rect_pipeline, GREEN)).center == GREEN


def test_textures_and_sampler_address_modes(gpu: GPUTester, nearest_sampler: GPUSampler) -> None:
    """텍스처 두 장의 샘플링, 반복 방식, 패스 도중 교체와 오류 처리를 검증합니다."""
    pipeline: GPUGraphicsPipeline = gpu.pipeline(TEXTURED_FRAGMENT_WGSL)
    linear: GPUSampler = gpu.device.create_gpu_sampler()
    checker: GPUTexture = gpu.texture(2, 2)
    gpu.upload(GPUTextureLocation(checker), bytes((*RED, *GREEN, *BLUE, 255, 255, 255, 255)), (2, 2, 1))
    gray: GPUTexture = _solid_texture(gpu, (128, 128, 128, 255))

    def textured(first: GPUTexture) -> RenderCommands:
        def record(render_pass: GPURenderPass) -> None:
            render_pass.bind_pipeline(pipeline)
            render_pass.bind_fragment_samplers(0, [(first, nearest_sampler)])
            render_pass.bind_fragment_samplers(1, [(gray, linear)])
            render_pass.draw(3)

        return record

    def replaced(render_pass: GPURenderPass) -> None:
        textured(checker)(render_pass)
        textured(gray)(render_pass)

    def missing(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.bind_fragment_samplers(0, [(checker, nearest_sampler)])
        render_pass.draw(3)

    image: RenderedImage = gpu.render(textured(checker))
    # 가로는 반복되어 x=40에서 빨강으로 돌아오고, 세로는 뒤집혀 y=40이 파랑, y=56이 빨강이 됩니다.
    assert image.pixel(8, 8) == (128, 0, 0, 255)
    assert image.pixel(24, 8) == (0, 128, 0, 255)
    assert image.pixel(8, 24) == (0, 0, 128, 255)
    assert image.pixel(40, 8) == (128, 0, 0, 255)
    assert image.pixel(8, 40) == (0, 0, 128, 255)
    assert image.pixel(8, 56) == (128, 0, 0, 255)
    assert gpu.render(replaced).pixel(8, 8) == (64, 64, 64, 255)

    with pytest.raises(RuntimeError, match="슬롯 1"):
        gpu.render(missing)
    with pytest.raises(RuntimeError, match="바인딩"):
        gpu.render(textured(gpu.texture(2, 2, usage=GPUTextureUsage.COLOR_TARGET)))
    with pytest.raises(RuntimeError, match="바인딩"):
        gpu.render(textured(gpu.texture(2, 2, texture_type=GPUTextureType.TEXTURE_2D_ARRAY, layers=2)))
    with pytest.raises(ValueError, match="슬롯 번호"):
        gpu.render(lambda render_pass: render_pass.bind_fragment_samplers(16, [(gray, linear)]))


@pytest.mark.parametrize(
    ("texture_type", "layers", "type_name", "coordinates", "expected_layer"),
    [
        (GPUTextureType.TEXTURE_2D_ARRAY, 2, "texture_2d_array<f32>", "vec2f(0.5), 1", 1),
        (GPUTextureType.CUBE, 6, "texture_cube<f32>", "vec3f(0.0, -1.0, 0.0)", 3),
        (GPUTextureType.TEXTURE_3D, 2, "texture_3d<f32>", "vec3f(0.5, 0.5, 0.9)", 1),
    ],
    ids=["array", "cube", "volume"],
)
def test_texture_dimensions(
    gpu: GPUTester,
    nearest_sampler: GPUSampler,
    texture_type: GPUTextureType,
    layers: int,
    type_name: str,
    coordinates: str,
    expected_layer: int,
) -> None:
    """배열·큐브맵·3차원 텍스처에서 지정한 레이어를 읽는지 검증합니다."""
    colors: list[Pixel] = [(index * 40, 255 - index * 40, 7, 255) for index in range(layers)]
    texture: GPUTexture = gpu.texture(1, 1, texture_type=texture_type, layers=layers)
    is_volume: bool = texture_type is GPUTextureType.TEXTURE_3D
    for index, color in enumerate(colors):
        location: GPUTextureLocation = GPUTextureLocation(
            texture, z=index if is_volume else 0, layer=0 if is_volume else index
        )
        gpu.upload(location, bytes(color), (1, 1, 1))

    pipeline: GPUGraphicsPipeline = gpu.pipeline(f"""
        @group(2) @binding(0) var t: {type_name};
        @group(2) @binding(1) var s: sampler;
        @fragment fn fs() -> @location(0) vec4f {{ return textureSample(t, s, {coordinates}); }}
    """)

    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.bind_fragment_samplers(0, [(texture, nearest_sampler)])
        render_pass.draw(3)

    assert gpu.render(record).center == colors[expected_layer]


@pytest.mark.parametrize(
    "texture_format",
    [GPUTextureFormat.D32_FLOAT, GPUTextureFormat.D24_UNORM_S8_UINT, GPUTextureFormat.D32_FLOAT_S8_UINT],
)
def test_depth_texture_sampling(gpu: GPUTester, nearest_sampler: GPUSampler, texture_format: GPUTextureFormat) -> None:
    """스텐실을 포함한 형식에서도 깊이 값을 셰이더로 읽는지 검증합니다."""
    usage: GPUTextureUsage = GPUTextureUsage.SAMPLER | GPUTextureUsage.DEPTH_STENCIL_TARGET
    if not gpu.device.supports_texture_format(texture_format, usage):
        pytest.skip(f"{texture_format.name} 형식을 지원하지 않는 장치입니다.")

    texture: GPUTexture = gpu.texture(TARGET_SIZE, TARGET_SIZE, texture_format, usage)
    command: GPUCommandBuffer = gpu.device.create_gpu_command_buffer()
    with command.begin_render_pass(
        GPUColorTargetOptions(GPUTarget.from_texture(gpu.color)),
        GPUDepthStencilTargetOptions(GPUTarget.from_texture(texture), store_op=GPUStoreOp.STORE, clear_depth=0.25),
    ):
        pass

    command.submit()
    pipeline: GPUGraphicsPipeline = gpu.pipeline("""
        @group(2) @binding(0) var t: texture_depth_2d;
        @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
            return vec4f(textureLoad(t, vec2i(p.xy), 0));
        }
    """)

    def record(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.bind_fragment_samplers(0, [(texture, nearest_sampler)])
        render_pass.draw(3)

    assert gpu.render(record).center == pytest.approx((64, 64, 64, 64), abs=1)


def test_graphics_storage_buffers(gpu: GPUTester) -> None:
    """정점·프래그먼트 저장 버퍼의 슬롯 연결과 누락 검출을 검증합니다."""
    usage: GPUBufferUsage = GPUBufferUsage.GRAPHICS_STORAGE_READ
    positions: GPUBuffer = gpu.buffer(struct.pack("12f", -1, -1, 0, 0, 3, -1, 0, 0, -1, 3, 0, 0), usage)
    colors: GPUBuffer = gpu.buffer(struct.pack("4f", 0, 0, 1, 1), usage)
    pipeline: GPUGraphicsPipeline = gpu.pipeline(
        """
        @group(2) @binding(33) var<storage> colors: array<vec4f>;
        @fragment fn fs() -> @location(0) vec4f { return colors[0]; }
        """,
        """
        @group(0) @binding(32) var<storage, read> positions: array<vec4f>;
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
            return vec4f(positions[i].xy, 0.5, 1.0);
        }
        """,
    )

    def without_colors(render_pass: GPURenderPass) -> None:
        render_pass.bind_pipeline(pipeline)
        render_pass.bind_vertex_storage_buffers(0, [positions])
        render_pass.draw(3)

    def complete(render_pass: GPURenderPass) -> None:
        render_pass.bind_fragment_storage_buffers(1, [colors])
        without_colors(render_pass)

    with pytest.raises(RuntimeError, match="저장 버퍼 슬롯 1"):
        gpu.render(without_colors)

    assert gpu.render(complete).center == BLUE
