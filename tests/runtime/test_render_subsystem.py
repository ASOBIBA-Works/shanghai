"""RenderSubsystem과 스왑 체인을 화면 대신 텍스처에 출력해 검증합니다."""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from typing import Any

import pytest
import wgpu

from anaheim.core import App, ConnectionID, Engine, SystemContext, SystemStatus
from anaheim.graphics import (
    GPUColorTargetDescription,
    GPUCommandBuffer,
    GPUDevice,
    GPUDeviceOptions,
    GPUGraphicsPipeline,
    GPUGraphicsPipelineOptions,
    GPUMesh,
    GPUShaderOptions,
    GPUShaderStage,
    GPUSwapChain,
    GPUTarget,
    GPUTextureFormat,
    GPUVertexAttribute,
    GPUVertexBufferDescription,
    GPUVertexElementFormat,
    RenderSubsystem,
)
from anaheim.platform import Display, DisplayOptions, DisplaySubsystem, EventSubsystem
from anaheim.platform import event_subsystem as event_subsystem_module

from .conftest import MockSDL
from .test_event_subsystem import MockEvent, MockEventSDL, MockWindowEvent

TRIANGLE_WGSL: str = """
@vertex fn vs(@location(0) position: vec2f) -> @builtin(position) vec4f { return vec4f(position, 0.5, 1.0); }
@fragment fn fs() -> @location(0) vec4f { return vec4f(0.0, 1.0, 0.0, 1.0); }
"""


class OffscreenCanvasContext:
    """창 표면 대신 읽을 수 있는 텍스처를 내주는 wgpu 캔버스 컨텍스트 대역을 제공합니다."""

    def __init__(self) -> None:
        self.available: bool = True
        self.configure_error: Exception | None = None
        self.present_count: int = 0
        self.size: tuple[int, int] = (0, 0)
        self.device: wgpu.GPUDevice | None = None
        self.texture_format: str = ""
        self.texture: wgpu.GPUTexture | None = None
        self.has_acquired_texture: bool = False

    def get_preferred_format(self, adapter: wgpu.GPUAdapter) -> str:
        return "bgra8unorm-srgb"

    def set_physical_size(self, width: int, height: int) -> None:
        self.size = (width, height)

    def configure(self, *, device: wgpu.GPUDevice, format: str) -> None:
        if self.configure_error is not None:
            raise self.configure_error

        self.device = device
        self.texture_format = format

    def unconfigure(self) -> None:
        self.device = None

    def get_current_texture(self) -> wgpu.GPUTexture:
        if not self.available:
            raise wgpu.DrawCancelled()

        # 실제 컨텍스트처럼 표시하기 전에는 같은 텍스처를 반환합니다.
        if self.has_acquired_texture and self.texture is not None:
            return self.texture

        assert self.device is not None
        self.has_acquired_texture = True
        self.texture = self.device.create_texture(
            size=(*self.size, 1),
            format=self.texture_format,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        return self.texture

    def present(self) -> None:
        self.present_count += 1
        self.has_acquired_texture = False

    def read_pixel(self, x: int, y: int) -> tuple[int, ...]:
        """마지막 프레임의 픽셀을 RGBA 순서로 읽습니다."""
        assert self.device is not None
        assert self.texture is not None
        data: Any = self.device.queue.read_texture(
            {"texture": self.texture, "origin": (x, y, 0)}, {"bytes_per_row": 4}, (1, 1, 1)
        )
        # wgpu의 ArrayLike는 bytes로 바꿀 수 있는 형식으로 선언되어 있지 않아 Any로 받습니다.
        blue, green, red, alpha = bytes(data)
        return red, green, blue, alpha


@dataclass(slots=True)
class RenderFixture:
    """렌더링 서브시스템 검증에 필요한 객체 묶음을 정의합니다."""

    engine: Engine
    """서브시스템이 등록된 엔진."""

    context: SystemContext
    """엔진 콜백에 전달할 컨텍스트."""

    events: EventSubsystem
    """창 이벤트를 전달하는 서브시스템."""

    displays: DisplaySubsystem
    """모의 창을 관리하는 서브시스템."""

    render: RenderSubsystem
    """검증 대상 서브시스템."""

    canvas: OffscreenCanvasContext
    """모든 창이 공유하는 캔버스 컨텍스트 대역."""

    commands: list[str]
    """명령 버퍼의 제출·취소 기록."""

    @property
    def device(self) -> GPUDevice:
        """서브시스템이 만든 GPU 장치를 반환합니다."""
        device: GPUDevice | None = self.render.device
        assert device is not None
        return device

    def startup(self) -> None:
        """엔진을 초기화합니다."""
        assert self.engine.startup(self.context) is SystemStatus.CONTINUE

    def render_frame(self) -> list[str]:
        """한 프레임을 처리하고 그동안의 제출·취소 기록을 반환합니다."""
        self.commands.clear()
        assert self.render.on_post_tick(self.context) is SystemStatus.CONTINUE
        return list(self.commands)


@pytest.fixture
def mock_event_sdl(monkeypatch: pytest.MonkeyPatch) -> MockEventSDL:
    """EventSubsystem용 모의 이벤트 바인딩 픽스처를 제공합니다."""
    sdl: MockEventSDL = MockEventSDL()
    monkeypatch.setattr(event_subsystem_module, "SDL", sdl)
    return sdl


@pytest.fixture
def canvas(monkeypatch: pytest.MonkeyPatch) -> OffscreenCanvasContext:
    """창 표면 생성을 텍스처 출력으로 바꾸는 대역을 제공합니다."""
    context: OffscreenCanvasContext = OffscreenCanvasContext()
    monkeypatch.setattr(Display, "_get_surface_info", lambda display: {})
    monkeypatch.setattr(wgpu.gpu, "get_canvas_context", lambda info: context)
    return context


@pytest.fixture
def fixture(
    gpu_backend: str,
    mock_sdl: MockSDL,
    mock_event_sdl: MockEventSDL,
    canvas: OffscreenCanvasContext,
    monkeypatch: pytest.MonkeyPatch,
) -> RenderFixture:
    """지정한 백엔드에서 동작하는 엔진과 서브시스템 묶음을 제공합니다."""
    commands: list[str] = []
    create_device = RenderSubsystem._create_device
    submit = GPUCommandBuffer.submit
    cancel = GPUCommandBuffer.cancel

    def create_backend_device(subsystem: RenderSubsystem, options: GPUDeviceOptions) -> GPUDevice:
        return create_device(subsystem, replace(options, driver_name=gpu_backend))

    def track_submit(command: GPUCommandBuffer) -> None:
        commands.append("submit")
        submit(command)

    def track_cancel(command: GPUCommandBuffer) -> None:
        commands.append("cancel")
        cancel(command)

    monkeypatch.setattr(RenderSubsystem, "_create_device", create_backend_device)
    monkeypatch.setattr(GPUCommandBuffer, "submit", track_submit)
    monkeypatch.setattr(GPUCommandBuffer, "cancel", track_cancel)

    engine: Engine = Engine()
    return RenderFixture(
        engine=engine,
        context=SystemContext(engine, App()),
        events=engine.add_subsystem(EventSubsystem),
        displays=engine.add_subsystem(DisplaySubsystem),
        render=engine.add_subsystem(RenderSubsystem),
        canvas=canvas,
        commands=commands,
    )


def test_displays_are_attached_on_startup_and_on_create(fixture: RenderFixture) -> None:
    """초기화 이전의 창과 이후에 만든 창이 각각 스왑 체인에 연결되는지 검증합니다."""
    assert fixture.render.priority == 20
    existing: Display = fixture.displays.create_display(DisplayOptions(caption="existing"))
    fixture.startup()
    assert fixture.device.is_valid
    assert fixture.render.has_swap_chain(existing.id)

    display: Display = fixture.displays.create_display(DisplayOptions(caption="new"))
    assert not fixture.render.has_swap_chain(display.id)
    # DisplayCreateEvent는 EventSubsystem.on_tick에서 전달되어 스왑 체인이 연결됩니다.
    assert fixture.events.on_tick(fixture.context) is SystemStatus.CONTINUE
    assert fixture.render.has_swap_chain(display.id)

    fixture.engine.shutdown(fixture.context)
    assert fixture.render.device is None
    assert not fixture.render.has_swap_chain(display.id)


def test_frame_shows_clear_color_and_triangle(fixture: RenderFixture, mock_sdl: MockSDL) -> None:
    """클리어 색과 콜백에서 그린 삼각형이 창 크기 변경 전후로 표시되는지 검증합니다."""
    display: Display = fixture.displays.create_display(DisplayOptions(width=64, height=64))
    fixture.startup()
    device: GPUDevice = fixture.device
    chain: GPUSwapChain = fixture.render.attach_display(display)
    chain.clear_color = (255, 0, 0, 255)
    assert chain.color_format is GPUTextureFormat.B8G8R8A8_UNORM

    pipeline: GPUGraphicsPipeline = device.create_gpu_graphics_pipeline(
        GPUGraphicsPipelineOptions(
            vertex_shader=device.create_gpu_shader(GPUShaderOptions(TRIANGLE_WGSL, GPUShaderStage.VERTEX, "vs")),
            fragment_shader=device.create_gpu_shader(GPUShaderOptions(TRIANGLE_WGSL, GPUShaderStage.FRAGMENT, "fs")),
            color_targets=(GPUColorTargetDescription(chain.color_format),),
            vertex_buffer_descriptions=(GPUVertexBufferDescription(0, 8),),
            vertex_attributes=(GPUVertexAttribute(0, 0, GPUVertexElementFormat.FLOAT2, 0),),
            depth_stencil_format=chain.depth_format,
        )
    )
    vertices: bytes = struct.pack("6f", -0.5, -0.5, 0.5, -0.5, 0.0, 0.5)
    mesh: GPUMesh = device.create_gpu_mesh(vertices, 8, struct.pack("3I", 0, 1, 2))

    def draw(context: SystemContext) -> None:
        command = fixture.render.command_buffer
        assert command is not None
        render_pass = command.active_render_pass
        assert render_pass is not None
        render_pass.bind_pipeline(pipeline)
        render_pass.bind_vertex_buffers(0, [(mesh.vertex_buffer, 0)])
        render_pass.bind_index_buffer(mesh.index_buffer)
        render_pass.draw_indexed(mesh.index_count)

    fixture.render.add_render_callback(draw)
    for present_count, size in enumerate([(64, 64), (100, 50)], start=1):
        display.client_size = size
        assert fixture.render_frame() == ["submit"]
        assert fixture.canvas.size == size
        assert fixture.canvas.present_count == present_count
        assert fixture.canvas.read_pixel(size[0] // 2, size[1] // 2) == (0, 255, 0, 255)
        assert fixture.canvas.read_pixel(2, 2) == (255, 0, 0, 255)

    fixture.engine.shutdown(fixture.context)


def test_render_callback_exposes_command_buffer(fixture: RenderFixture) -> None:
    """콜백 동안 명령 버퍼에서 창과 렌더 패스를 조회하고, 스왑 체인은 해제할 수 없는지 검증합니다."""
    display: Display = fixture.displays.create_display()
    fixture.startup()
    recorded: list[GPUCommandBuffer] = []

    def on_render(context: SystemContext) -> None:
        command: GPUCommandBuffer | None = fixture.render.command_buffer
        assert command is not None
        assert command.display is display
        assert command.active_compute_pass is None
        assert command.active_copy_pass is None
        render_pass = command.active_render_pass
        assert render_pass is not None
        assert render_pass.color_target.size == display.pixel_size
        assert render_pass.depth_target is not None
        with pytest.raises(RuntimeError, match="해제할 수 없습니다"):
            fixture.render.detach_display(display)

        recorded.append(command)

    connection_id: ConnectionID = fixture.render.add_render_callback(on_render)
    fixture.render_frame()
    assert len(recorded) == 1
    assert fixture.render.command_buffer is None
    assert recorded[0].display is None
    assert recorded[0].active_render_pass is None

    fixture.render.remove_render_callback(connection_id)
    fixture.render_frame()
    assert len(recorded) == 1
    fixture.engine.shutdown(fixture.context)


def test_render_callback_cannot_detach_other_display(fixture: RenderFixture) -> None:
    """콜백에서는 아직 그리지 않은 창과 이미 그린 창 모두 해제할 수 없고, 콜백 밖에서는 해제되는지 검증합니다."""
    first: Display = fixture.displays.create_display()
    second: Display = fixture.displays.create_display()
    fixture.startup()
    recorded: list[Display] = []

    def on_render(context: SystemContext) -> None:
        command: GPUCommandBuffer | None = fixture.render.command_buffer
        assert command is not None and command.display is not None
        other: Display = second if command.display is first else first
        with pytest.raises(RuntimeError, match="해제할 수 없습니다"):
            fixture.render.detach_display(other)

        recorded.append(command.display)

    fixture.render.add_render_callback(on_render)
    fixture.render_frame()
    assert recorded == [first, second]
    assert fixture.render.has_swap_chain(first.id) and fixture.render.has_swap_chain(second.id)

    assert fixture.render.detach_display(second)
    fixture.engine.shutdown(fixture.context)


def test_swap_chain_is_released_before_window_is_destroyed(
    fixture: RenderFixture, mock_event_sdl: MockEventSDL
) -> None:
    """닫기 요청 시 창보다 스왑 체인이 먼저 해제되는지 검증합니다."""
    display: Display = fixture.displays.create_display()
    fixture.startup()
    mock_event_sdl.events.append(
        MockEvent(type=mock_event_sdl.EVENT_WINDOW_CLOSE_REQUESTED, window=MockWindowEvent(windowID=display.id))
    )
    assert fixture.events.on_pre_tick(fixture.context) is SystemStatus.CONTINUE
    assert fixture.events.on_tick(fixture.context) is SystemStatus.CONTINUE
    assert not fixture.render.has_swap_chain(display.id)
    assert fixture.canvas.device is None
    assert fixture.displays.is_display_valid(display)

    assert fixture.displays.on_post_tick(fixture.context) is SystemStatus.SUCCESS
    assert not fixture.displays.is_display_valid(display)
    fixture.engine.shutdown(fixture.context)


def test_frame_is_cancelled_without_target(fixture: RenderFixture, mock_sdl: MockSDL) -> None:
    """표면 텍스처가 없거나 창이 최소화되면 표시하지 않고 취소하는지 검증합니다."""
    fixture.displays.create_display()
    fixture.startup()
    fixture.canvas.available = False
    assert fixture.render_frame() == ["cancel"]

    fixture.canvas.available = True
    (window,) = mock_sdl.windows.values()
    window.flags = mock_sdl.WINDOW_MINIMIZED
    assert fixture.render_frame() == ["cancel"]

    window.flags = 0
    window.size = (0, 0)
    assert fixture.render_frame() == ["cancel"]
    assert fixture.canvas.present_count == 0

    window.size = (64, 64)
    assert fixture.render_frame() == ["submit"]
    assert fixture.canvas.present_count == 1
    fixture.engine.shutdown(fixture.context)


def _assert_frame_is_discarded(fixture: RenderFixture, message: str, commands: list[str]) -> None:
    fixture.commands.clear()
    with pytest.raises(RuntimeError, match=message):
        fixture.render.on_post_tick(fixture.context)

    assert fixture.commands == commands
    assert fixture.canvas.present_count == 0
    assert fixture.canvas.has_acquired_texture
    assert fixture.render.command_buffer is None


def test_frame_is_discarded_when_callback_fails(fixture: RenderFixture) -> None:
    """콜백이 실패하면 표시하지 않고, 같은 타깃을 다음 프레임에 지우고 다시 쓰는지 검증합니다."""
    display: Display = fixture.displays.create_display()
    fixture.startup()
    fixture.render.attach_display(display).clear_color = (255, 0, 0, 255)

    def fail(context: SystemContext) -> None:
        raise RuntimeError("콜백 오류")

    connection_id: ConnectionID = fixture.render.add_render_callback(fail)
    _assert_frame_is_discarded(fixture, "콜백 오류", ["cancel"])

    unpresented: wgpu.GPUTexture | None = fixture.canvas.texture
    fixture.render.remove_render_callback(connection_id)
    assert fixture.render_frame() == ["submit"]
    assert fixture.canvas.present_count == 1
    assert fixture.canvas.texture is unpresented
    assert fixture.canvas.read_pixel(2, 2) == (255, 0, 0, 255)
    fixture.engine.shutdown(fixture.context)


@pytest.mark.parametrize(
    ("owner", "method", "commands"),
    [(GPUSwapChain, "acquire_depth_target", ["cancel"]), (wgpu.GPUQueue, "submit", ["submit"])],
    ids=["depth-target", "submit"],
)
def test_frame_is_discarded_when_rendering_fails(
    fixture: RenderFixture, monkeypatch: pytest.MonkeyPatch, owner: type, method: str, commands: list[str]
) -> None:
    """컬러 타깃 획득 이후의 준비나 제출이 실패하면 화면에 표시하지 않는지 검증합니다."""
    fixture.displays.create_display()
    fixture.startup()
    target: type = type(fixture.device._native_device.queue) if owner is wgpu.GPUQueue else owner

    def fail(*args: object) -> None:
        raise RuntimeError("준비 오류")

    with monkeypatch.context() as patch:
        patch.setattr(target, method, fail)
        _assert_frame_is_discarded(fixture, "준비 오류", commands)

    assert fixture.render_frame() == ["submit"]
    fixture.engine.shutdown(fixture.context)


def test_present_failure_does_not_skip_other_windows(fixture: RenderFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """한 창의 표시가 실패해도 나머지 창을 표시한 뒤 첫 오류를 전달하는지 검증합니다."""
    for _ in range(3):
        fixture.displays.create_display()

    fixture.startup()
    present = GPUSwapChain.present
    attempted: list[GPUSwapChain] = []

    def fail_first_two(chain: GPUSwapChain) -> None:
        attempted.append(chain)
        if len(attempted) <= 2:
            raise RuntimeError(f"표시 오류 {len(attempted)}")

        present(chain)

    with monkeypatch.context() as patch:
        patch.setattr(GPUSwapChain, "present", fail_first_two)
        fixture.commands.clear()
        with pytest.raises(RuntimeError, match="표시 오류 1"):
            fixture.render.on_post_tick(fixture.context)

    assert len(set(map(id, attempted))) == 3
    assert fixture.commands == ["submit"]
    assert fixture.canvas.present_count == 1
    assert fixture.render_frame() == ["submit"]
    fixture.engine.shutdown(fixture.context)


def test_swap_chain_reuses_depth_until_resized(fixture: RenderFixture) -> None:
    """크기가 같으면 깊이 텍스처를 재사용하고 달라지면 교체하는지 검증합니다."""
    display: Display = fixture.displays.create_display()
    fixture.startup()
    chain: GPUSwapChain = fixture.render.attach_display(display)
    first: GPUTarget = chain.acquire_depth_target(fixture.device, (64, 64))
    first_texture = chain._depth_texture
    assert first.texture_format is GPUTextureFormat.D32_FLOAT

    chain.acquire_depth_target(fixture.device, (64, 64))
    assert chain._depth_texture is first_texture
    assert chain.acquire_depth_target(fixture.device, (128, 32)).size == (128, 32)
    assert first_texture is not None
    assert not first_texture.is_valid

    assert fixture.render.detach_display(display)
    assert not chain.is_valid
    with pytest.raises(RuntimeError, match="해제"):
        chain.acquire_color_target()

    fixture.engine.shutdown(fixture.context)


def test_failed_swap_chain_is_not_registered(fixture: RenderFixture) -> None:
    """표면 구성에 실패하면 오류를 알리고 스왑 체인을 등록하지 않는지 검증합니다."""
    fixture.startup()
    fixture.canvas.configure_error = ValueError("지원하지 않는 형식")
    display: Display = fixture.displays.create_display()
    with pytest.raises(RuntimeError, match="스왑 체인 구성"):
        fixture.render.attach_display(display)

    assert not fixture.render.has_swap_chain(display.id)
    fixture.engine.shutdown(fixture.context)
