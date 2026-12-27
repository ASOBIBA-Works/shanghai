"""RenderSubsystem과 EventSubsystem·DisplaySubsystem 연동을 검증합니다."""

from __future__ import annotations

import pytest

from anaheim.core import App, ConnectionID, Engine, SystemContext, SystemStatus
from anaheim.graphics import GPUColor, GPUDeviceOptions, RenderSubsystem
from anaheim.platform import (
    Display,
    DisplayOptions,
    DisplaySubsystem,
    EventSubsystem,
)
from anaheim.platform import event_subsystem as event_subsystem_module

from .conftest import MockSDL
from .mock_gpu_sdl import MockGPUSDL, patch_gpu_sdl
from .test_event_subsystem import MockEvent, MockEventSDL, MockWindowEvent


@pytest.fixture
def mock_gpu_sdl(monkeypatch: pytest.MonkeyPatch) -> MockGPUSDL:
    """graphics 모듈용 모의 SDL3 GPU 픽스처를 제공합니다."""
    return patch_gpu_sdl(monkeypatch)


@pytest.fixture
def mock_event_sdl(monkeypatch: pytest.MonkeyPatch) -> MockEventSDL:
    """EventSubsystem용 모의 이벤트 바인딩 픽스처를 제공합니다."""
    sdl: MockEventSDL = MockEventSDL()
    monkeypatch.setattr(event_subsystem_module, "SDL", sdl)
    return sdl


def test_render_subsystem_priority_create_device_and_attach_existing(
    mock_sdl: MockSDL,
    mock_gpu_sdl: MockGPUSDL,
    mock_event_sdl: MockEventSDL,
) -> None:
    """우선순위(20), create_device 중복 방지 및 기존 창 스왑 체인 연결을 검증합니다."""
    engine: Engine = Engine()
    engine.add_subsystem(EventSubsystem)
    display_subsystem: DisplaySubsystem = engine.add_subsystem(DisplaySubsystem)
    render_subsystem: RenderSubsystem = engine.add_subsystem(RenderSubsystem)
    assert render_subsystem.priority == 20

    render_subsystem.clear_color = GPUColor(0.1, 0.2, 0.3, 1.0)
    context: SystemContext = SystemContext(engine, App())

    assert engine.startup(context) is SystemStatus.CONTINUE
    assert render_subsystem.device is None

    existing_display: Display = display_subsystem.create_display(DisplayOptions(caption="existing"))
    render_subsystem.create_device(GPUDeviceOptions(debug_mode=True))
    assert render_subsystem.has_swap_chain(existing_display.id)

    with pytest.raises(RuntimeError, match="이미 생성"):
        render_subsystem.create_device()

    display: Display = display_subsystem.create_display(DisplayOptions(caption="test"))
    assert not render_subsystem.has_swap_chain(display.id)

    # DisplayCreateEvent는 EventSubsystem.on_tick에서 전달되어 스왑 체인이 연결됩니다.
    event_subsystem = engine.get_subsystem(EventSubsystem)
    assert event_subsystem is not None
    assert event_subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert render_subsystem.has_swap_chain(display.id)

    engine.shutdown(context)
    assert render_subsystem.device is None
    assert not render_subsystem.has_swap_chain(display.id)


def test_render_signal_callback_and_close_before_destroy(
    mock_sdl: MockSDL,
    mock_gpu_sdl: MockGPUSDL,
    mock_event_sdl: MockEventSDL,
) -> None:
    """렌더 콜백 SystemContext 전달과 DisplayCloseEvent의 선행 스왑 체인 해제를 검증합니다."""
    engine: Engine = Engine()
    event_subsystem: EventSubsystem = engine.add_subsystem(EventSubsystem)
    display_subsystem: DisplaySubsystem = engine.add_subsystem(DisplaySubsystem)
    render_subsystem: RenderSubsystem = engine.add_subsystem(RenderSubsystem)
    context: SystemContext = SystemContext(engine, App())

    seen_display_ids: list[int | None] = []

    def _on_render(ctx: SystemContext) -> None:
        subsystem: RenderSubsystem | None = ctx.engine.get_subsystem(RenderSubsystem)
        assert subsystem is not None
        assert subsystem.active_render_pass is not None
        assert subsystem.active_color_target is not None
        assert subsystem.active_depth_target is not None
        assert subsystem.active_command_buffer is not None
        seen_display_ids.append(subsystem.active_render_display_id)

    conn_id: ConnectionID = render_subsystem.add_render_callback(_on_render)
    assert engine.startup(context) is SystemStatus.CONTINUE
    render_subsystem.create_device()
    display: Display = display_subsystem.create_display(DisplayOptions(caption="win"))
    event_subsystem.on_tick(context)
    assert render_subsystem.has_swap_chain(display.id)

    assert render_subsystem.on_post_tick(context) is SystemStatus.CONTINUE
    assert seen_display_ids == [display.id]

    render_subsystem.remove_render_callback(conn_id)
    seen_display_ids.clear()
    assert render_subsystem.on_post_tick(context) is SystemStatus.CONTINUE
    assert seen_display_ids == []

    # 닫기 요청 이벤트가 오면 on_tick에서 스왑 체인이 먼저 해제되고 on_post_tick에서 창이 파괴됩니다.
    mock_gpu_sdl.calls.clear()
    mock_sdl.calls.clear()
    mock_event_sdl.events.append(
        MockEvent(type=mock_event_sdl.EVENT_WINDOW_CLOSE_REQUESTED, window=MockWindowEvent(windowID=display.id))
    )
    assert event_subsystem.on_pre_tick(context) is SystemStatus.CONTINUE
    assert event_subsystem.on_tick(context) is SystemStatus.CONTINUE
    assert not render_subsystem.has_swap_chain(display.id)
    assert any(call[0] == "ReleaseWindowFromGPUDevice" for call in mock_gpu_sdl.calls)

    assert display_subsystem.on_post_tick(context) is SystemStatus.SUCCESS
    assert not display_subsystem.is_display_valid(display)
    engine.shutdown(context)


def test_post_tick_cancel_when_minimized_and_submit_on_callback_error(
    mock_sdl: MockSDL,
    mock_gpu_sdl: MockGPUSDL,
    mock_event_sdl: MockEventSDL,
) -> None:
    """타깃 미획득 시 cancel, 타깃 획득 후 콜백 예외 시 submit 규칙을 검증합니다."""
    engine: Engine = Engine()
    engine.add_subsystem(EventSubsystem)
    display_subsystem: DisplaySubsystem = engine.add_subsystem(DisplaySubsystem)
    render_subsystem: RenderSubsystem = engine.add_subsystem(RenderSubsystem)
    context: SystemContext = SystemContext(engine, App())

    assert engine.startup(context) is SystemStatus.CONTINUE
    render_subsystem.create_device()
    display: Display = display_subsystem.create_display(DisplayOptions(caption="win"))
    render_subsystem.attach_display(display)

    mock_gpu_sdl.calls.clear()
    mock_gpu_sdl.swapchain_available = False
    assert render_subsystem.on_post_tick(context) is SystemStatus.CONTINUE
    assert any(call[0] == "CancelGPUCommandBuffer" for call in mock_gpu_sdl.calls)
    assert not any(call[0] == "SubmitGPUCommandBuffer" for call in mock_gpu_sdl.calls)

    def _boom(ctx: SystemContext) -> None:
        raise RuntimeError("콜백 오류")

    render_subsystem.add_render_callback(_boom)
    mock_gpu_sdl.calls.clear()
    mock_gpu_sdl.swapchain_available = True
    with pytest.raises(RuntimeError, match="콜백 오류"):
        render_subsystem.on_post_tick(context)

    assert any(call[0] == "SubmitGPUCommandBuffer" for call in mock_gpu_sdl.calls)
    assert not any(call[0] == "CancelGPUCommandBuffer" for call in mock_gpu_sdl.calls)

    render_subsystem.detach_display(display.id)
    engine.shutdown(context)
