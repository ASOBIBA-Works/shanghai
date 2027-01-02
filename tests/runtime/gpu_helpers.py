"""실제 GPU 장치로 그래픽스 계층을 검증할 때 공유하는 도우미를 제공합니다."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from shanghai.graphics.gpu import (
    GPUBuffer,
    GPUBufferLocation,
    GPUBufferOptions,
    GPUBufferUsage,
    GPUColorTargetBlendState,
    GPUColorTargetDescription,
    GPUColorTargetOptions,
    GPUCommandBuffer,
    GPUCullMode,
    GPUDepthStencilState,
    GPUDepthStencilTargetOptions,
    GPUDevice,
    GPUGraphicsPipeline,
    GPUGraphicsPipelineOptions,
    GPUIndexElementSize,
    GPULoadOp,
    GPUPrimitiveTopology,
    GPURasterizerState,
    GPURenderPass,
    GPUShader,
    GPUShaderOptions,
    GPUShaderStage,
    GPUTarget,
    GPUTexture,
    GPUTextureFormat,
    GPUTextureLocation,
    GPUTextureOptions,
    GPUTextureTransferInfo,
    GPUTextureType,
    GPUTextureUsage,
    GPUTransferBuffer,
    GPUTransferBufferLocation,
    GPUTransferBufferOptions,
    GPUTransferBufferUsage,
    GPUVertexAttribute,
    GPUVertexBufferDescription,
)

type RenderCommands = Callable[[GPURenderPass], object]
"""렌더 패스에 명령을 기록하는 함수."""

type Pixel = tuple[int, int, int, int]
"""8비트 채널 네 개로 이루어진 픽셀 값."""

TARGET_SIZE: int = 64
"""도우미가 그리는 정사각형 렌더 타깃의 한 변 픽셀 수."""

RED: Pixel = (255, 0, 0, 255)
GREEN: Pixel = (0, 255, 0, 255)
BLUE: Pixel = (0, 0, 255, 255)
CLEAR: Pixel = (0, 0, 0, 255)

FULLSCREEN_VERTEX_WGSL: str = """
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);
}
"""
"""정점 버퍼 없이 화면 전체를 덮는 삼각형을 그리는 정점 셰이더."""


class RenderedImage:
    """그리기 결과의 픽셀 조회 기능을 제공합니다."""

    def __init__(self, data: bytes, width: int) -> None:
        self._data: bytes = data
        self._width: int = width

    def __contains__(self, pixel: Pixel) -> bool:
        return any(self._data[start : start + 4] == bytes(pixel) for start in range(0, len(self._data), 4))

    def pixel(self, x: int, y: int) -> Pixel:
        """왼쪽 위를 원점으로 하는 좌표의 픽셀 값을 반환합니다."""
        start: int = (y * self._width + x) * 4
        red, green, blue, alpha = self._data[start : start + 4]
        return red, green, blue, alpha

    @property
    def center(self) -> Pixel:
        """가운데 픽셀 값을 반환합니다."""
        return self.pixel(self._width // 2, self._width // 2)


class GPUTester:
    """GPU 리소스 준비와 결과 회수 과정을 줄이는 기능을 제공합니다."""

    def __init__(self, device: GPUDevice) -> None:
        self.device: GPUDevice = device
        self.color: GPUTexture = self.texture(TARGET_SIZE, TARGET_SIZE, usage=GPUTextureUsage.COLOR_TARGET)
        self.depth: GPUTexture = self.texture(
            TARGET_SIZE, TARGET_SIZE, GPUTextureFormat.D32_FLOAT, GPUTextureUsage.DEPTH_STENCIL_TARGET
        )

    def upload_buffer(self, size: int, data: bytes | None = None) -> GPUTransferBuffer:
        """업로드용 전송 버퍼를 만들고 데이터가 있으면 기록합니다."""
        buffer: GPUTransferBuffer = self.device.create_gpu_transfer_buffer(
            GPUTransferBufferOptions(GPUTransferBufferUsage.UPLOAD, size)
        )
        if data is not None:
            buffer.write(self.device, data)

        return buffer

    def download_buffer(self, size: int) -> GPUTransferBuffer:
        """다운로드용 전송 버퍼를 만듭니다."""
        return self.device.create_gpu_transfer_buffer(GPUTransferBufferOptions(GPUTransferBufferUsage.DOWNLOAD, size))

    def buffer(self, data: bytes, usage: GPUBufferUsage = GPUBufferUsage.VERTEX) -> GPUBuffer:
        """지정한 내용으로 채운 GPU 버퍼를 만듭니다."""
        buffer: GPUBuffer = self.device.create_gpu_buffer(GPUBufferOptions(usage, len(data)))
        command: GPUCommandBuffer = self.device.create_gpu_command_buffer()
        with command.begin_copy_pass() as copy_pass:
            copy_pass.upload_buffer(
                GPUTransferBufferLocation(self.upload_buffer(len(data), data)), GPUBufferLocation(buffer), len(data)
            )

        command.submit()
        return buffer

    def read_buffer(self, buffer: GPUBuffer, size: int | None = None) -> bytes:
        """GPU 버퍼의 앞부분을 바이트열로 읽습니다."""
        read_size: int = buffer.size if size is None else size
        target: GPUTransferBuffer = self.download_buffer(read_size)
        command: GPUCommandBuffer = self.device.create_gpu_command_buffer()
        with command.begin_copy_pass() as copy_pass:
            copy_pass.download_buffer(GPUBufferLocation(buffer), GPUTransferBufferLocation(target), read_size)

        command.submit()
        return target.read(self.device, read_size)

    def texture(
        self,
        width: int,
        height: int,
        texture_format: GPUTextureFormat = GPUTextureFormat.R8G8B8A8_UNORM,
        usage: GPUTextureUsage = GPUTextureUsage.SAMPLER,
        *,
        texture_type: GPUTextureType = GPUTextureType.TEXTURE_2D,
        layers: int = 1,
        levels: int = 1,
    ) -> GPUTexture:
        """지정한 크기와 용도의 GPU 텍스처를 만듭니다."""
        return self.device.create_gpu_texture(
            GPUTextureOptions(
                width=width,
                height=height,
                texture_format=texture_format,
                usage=usage,
                texture_type=texture_type,
                layer_count_or_depth=layers,
                num_levels=levels,
            )
        )

    def upload(
        self,
        location: GPUTextureLocation,
        data: bytes,
        size: tuple[int, int, int],
        *,
        offset: int = 0,
        pixels_per_row: int = 0,
    ) -> None:
        """전송 버퍼를 거쳐 텍스처 영역에 데이터를 올립니다."""
        source: GPUTransferBuffer = self.upload_buffer(offset + len(data), bytes(offset) + data)
        command: GPUCommandBuffer = self.device.create_gpu_command_buffer()
        with command.begin_copy_pass() as copy_pass:
            copy_pass.upload_texture(GPUTextureTransferInfo(source, offset, pixels_per_row), location, size)

        command.submit()

    def download(
        self,
        location: GPUTextureLocation,
        size: tuple[int, int, int],
        *,
        offset: int = 0,
        pixels_per_row: int = 0,
    ) -> bytes:
        """4바이트 픽셀 텍스처 영역을 행 사이 여백 없이 읽습니다."""
        width, height, depth = size
        row_pitch: int = (pixels_per_row or width) * 4
        row_count: int = height * depth
        target: GPUTransferBuffer = self.download_buffer(offset + row_pitch * row_count)
        command: GPUCommandBuffer = self.device.create_gpu_command_buffer()
        with command.begin_copy_pass() as copy_pass:
            copy_pass.download_texture(location, GPUTextureTransferInfo(target, offset, pixels_per_row), size)

        command.submit()
        data: bytes = target.read(self.device, row_pitch * row_count, offset=offset)
        return b"".join(data[row * row_pitch : row * row_pitch + width * 4] for row in range(row_count))

    def shader(self, code: str, stage: GPUShaderStage, entry_point: str | None = None) -> GPUShader:
        """WGSL 셰이더를 만들며 진입점을 생략하면 vs 또는 fs를 사용합니다."""
        default_name: str = "vs" if stage is GPUShaderStage.VERTEX else "fs"
        return self.device.create_gpu_shader(GPUShaderOptions(code, stage, entry_point or default_name))

    def pipeline(
        self,
        fragment: str | GPUShader,
        vertex: str | GPUShader = FULLSCREEN_VERTEX_WGSL,
        *,
        vertex_buffers: Sequence[GPUVertexBufferDescription] = (),
        vertex_attributes: Sequence[GPUVertexAttribute] = (),
        topology: GPUPrimitiveTopology = GPUPrimitiveTopology.TRIANGLE_LIST,
        rasterizer: GPURasterizerState | None = None,
        blend: GPUColorTargetBlendState | None = None,
        depth: GPUDepthStencilState | None = None,
        depth_format: GPUTextureFormat | None = None,
        strip_index_element_size: GPUIndexElementSize | None = None,
    ) -> GPUGraphicsPipeline:
        """R8G8B8A8_UNORM 타깃 하나에 그리는 그래픽스 파이프라인을 만듭니다."""
        return self.device.create_gpu_graphics_pipeline(
            GPUGraphicsPipelineOptions(
                vertex_shader=self.shader(vertex, GPUShaderStage.VERTEX) if isinstance(vertex, str) else vertex,
                fragment_shader=(
                    self.shader(fragment, GPUShaderStage.FRAGMENT) if isinstance(fragment, str) else fragment
                ),
                color_targets=(
                    GPUColorTargetDescription(GPUTextureFormat.R8G8B8A8_UNORM, blend or GPUColorTargetBlendState()),
                ),
                vertex_buffer_descriptions=tuple(vertex_buffers),
                vertex_attributes=tuple(vertex_attributes),
                primitive_topology=topology,
                rasterizer_state=rasterizer or GPURasterizerState(cull_mode=GPUCullMode.NONE),
                depth_stencil_state=depth or GPUDepthStencilState(),
                depth_stencil_format=depth_format,
                strip_index_element_size=strip_index_element_size,
            )
        )

    def render(self, *passes: RenderCommands, with_depth: bool = False) -> RenderedImage:
        """명령 버퍼 하나에 패스를 차례로 기록해 제출하고 결과 이미지를 반환합니다."""
        command: GPUCommandBuffer = self.device.create_gpu_command_buffer()
        for index, record in enumerate(passes):
            color_target: GPUColorTargetOptions = GPUColorTargetOptions(
                GPUTarget.from_texture(self.color),
                load_op=GPULoadOp.LOAD if index else GPULoadOp.CLEAR,
                clear_color=(0, 0, 0, 255),
            )
            depth_target: GPUDepthStencilTargetOptions | None = (
                GPUDepthStencilTargetOptions(GPUTarget.from_texture(self.depth)) if with_depth else None
            )
            with command.begin_render_pass(color_target, depth_target) as render_pass:
                record(render_pass)

        command.submit()
        data: bytes = self.download(GPUTextureLocation(self.color), (TARGET_SIZE, TARGET_SIZE, 1))
        return RenderedImage(data, TARGET_SIZE)
