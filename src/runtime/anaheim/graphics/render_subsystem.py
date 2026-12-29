"""GPU 장치와 창별 스왑 체인, 프레임 렌더링 콜백을 관리하는 서브시스템을 제공합니다."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, ClassVar, override

import wgpu
from wgpu.backends.wgpu_native.extras import set_instance_extras

from ..core import ConnectionID, EngineSubsystem, Signal, SystemStatus
from ..platform import Display, DisplayCloseEvent, DisplayCreateEvent, DisplaySubsystem, EventSubsystem
from .gpu_device import GPUDevice, GPUDeviceOptions
from .gpu_render_pass import GPUColorTargetOptions, GPUDepthStencilTargetOptions, GPURenderPass
from .gpu_types import GPUColor, GPULoadOp, GPUStoreOp

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..core import SystemContext
    from .gpu_command_buffer import GPUCommandBuffer
    from .gpu_swap_chain import GPUSwapChain
    from .gpu_target import GPUTarget


class RenderSubsystem(EngineSubsystem):
    """GPU 장치 수명, 창별 스왑 체인 관리 및 프레임 렌더링 명령 기록을 제공합니다."""

    _ADAPTER_PRIORITIES: ClassVar[dict[str, int]] = {"DiscreteGPU": 0, "IntegratedGPU": 1, "CPU": 3}
    """어댑터 유형별 선택 순위, 낮을수록 우선하며 CPU는 WARP 같은 소프트웨어 렌더러."""

    _UNKNOWN_ADAPTER_PRIORITY: ClassVar[int] = 2
    """유형을 알 수 없는 어댑터의 선택 순위."""

    _OPTIONAL_FEATURES: ClassVar[tuple[str, ...]] = ("polygon-mode-line", "depth32float-stencil8")
    """어댑터가 지원할 때만 활성화할 wgpu 장치 기능 이름."""

    def __init__(self) -> None:
        """빈 장치·스왑 체인 상태로 렌더 서브시스템을 초기화합니다."""
        super().__init__(20)
        self._device: GPUDevice | None = None
        self._swap_chains: dict[int, GPUSwapChain] = {}
        self._clear_color: GPUColor = GPUColor(0.0, 0.0, 0.0, 1.0)
        self._render_signal: Signal[SystemContext] = Signal()
        self._context: SystemContext | None = None
        self._display_create_connection: ConnectionID | None = None
        self._display_close_connection: ConnectionID | None = None
        self._active_render_display_id: int | None = None
        self._active_command_buffer: GPUCommandBuffer | None = None
        self._active_render_pass: GPURenderPass | None = None
        self._active_color_target: GPUTarget | None = None
        self._active_depth_target: GPUTarget | None = None

    @property
    def clear_color(self) -> GPUColor:
        """각 창 렌더 패스 시작 시 사용하는 기본 클리어 색상을 반환합니다."""
        return self._clear_color

    @clear_color.setter
    def clear_color(self, value: GPUColor) -> None:
        self._clear_color = value

    @property
    def device(self) -> GPUDevice | None:
        """소유 중인 GPU 장치를 반환하며 시작 전·종료 후에는 None을 반환합니다."""
        return self._device

    @property
    def active_render_display_id(self) -> int | None:
        """현재 렌더링 콜백이 기록 중인 창 식별자를 반환합니다."""
        return self._active_render_display_id

    @property
    def active_command_buffer(self) -> GPUCommandBuffer | None:
        """현재 프레임의 렌더링 명령을 기록 중인 명령 버퍼를 반환합니다."""
        return self._active_command_buffer

    @property
    def active_render_pass(self) -> GPURenderPass | None:
        """현재 렌더링 콜백이 기록 중인 활성 렌더 패스를 반환합니다."""
        return self._active_render_pass

    @property
    def active_color_target(self) -> GPUTarget | None:
        """현재 렌더링 콜백이 출력하는 스왑 체인 컬러 타깃을 반환합니다."""
        return self._active_color_target

    @property
    def active_depth_target(self) -> GPUTarget | None:
        """현재 렌더링 콜백이 사용하는 스왑 체인 깊이 타깃을 반환합니다."""
        return self._active_depth_target

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """엔진이 해당 서브시스템을 초기화할 때 GPU 장치를 생성하고 창 이벤트를 구독합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            초기화 성공 시 CONTINUE

        Raises:
            RuntimeError: GPU 장치 생성 또는 기존 창 연결에 실패한 경우
        """
        self._context = context
        options: GPUDeviceOptions = GPUDeviceOptions()
        self._device = self._create_device(options)

        event_subsystem: EventSubsystem | None = context.engine.get_subsystem(EventSubsystem)
        if event_subsystem is not None:
            self._display_create_connection = event_subsystem.add_listener(DisplayCreateEvent, self._on_display_create)
            self._display_close_connection = event_subsystem.add_listener(DisplayCloseEvent, self._on_display_close)

        self._attach_existing_displays()
        return SystemStatus.CONTINUE

    @override
    def on_post_tick(self, context: SystemContext) -> SystemStatus:
        """앱 갱신이 끝난 뒤 등록된 각 창에 한 프레임의 렌더링 명령을 기록·제출합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            프레임 제출을 마치면 CONTINUE

        Raises:
            RuntimeError: 명령 버퍼 획득, 타깃 획득, 패스 기록, 제출 또는 화면 표시에 실패한 경우

        Note:
            EventSubsystem이 등록된 경우 창 닫기 요청 시 DisplayCloseEvent가 on_tick에 전달되어
            DisplaySubsystem.on_post_tick보다 먼저 스왑 체인이 해제됩니다.
            destroy_display()를 직접 호출하는 경우에는 먼저 detach_display()를 호출해야 합니다.
            타깃을 획득한 모든 창의 기록과 제출이 성공해야 화면에 표시하며, 그 전에 실패하면 해당 프레임을 버립니다.
            표시 단계에서는 한 창이 실패해도 나머지 창을 모두 표시한 뒤 첫 번째 오류를 전달합니다.
        """
        device: GPUDevice | None = self._device
        if device is None or not self._swap_chains:
            return SystemStatus.CONTINUE

        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        command_buffer: GPUCommandBuffer = device.create_gpu_command_buffer()
        acquired_swap_chains: list[GPUSwapChain] = []
        try:
            for display_id, swap_chain in tuple(self._swap_chains.items()):
                if display_subsystem is not None:
                    display: Display | None = display_subsystem.find_display_by_id(display_id)
                    if display is None or display.should_close:
                        continue

                color_target: GPUTarget | None = swap_chain.acquire_color_target()
                if color_target is None:
                    continue

                acquired_swap_chains.append(swap_chain)
                depth_target: GPUTarget = swap_chain.acquire_depth_target(device, color_target.size)
                self._record_display(context, command_buffer, display_id, color_target, depth_target)

            if not acquired_swap_chains:
                command_buffer.cancel()
                return SystemStatus.CONTINUE

            command_buffer.submit()
            self._present_swap_chains(acquired_swap_chains)
        except BaseException:
            # 표시하지 않은 타깃은 다음 프레임에 다시 획득해 지우므로, 제출 전 실패라면 기록한 명령만 버립니다.
            if command_buffer.is_valid:
                command_buffer.cancel()

            raise

        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        """이벤트 구독을 해제하고 모든 스왑 체인과 GPU 장치를 역순으로 안전하게 해제합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Note:
            개별 스왑 체인 해제 중 예외가 발생하더라도 나머지 스왑 체인을 끝까지 해제한 뒤 장치를 닫습니다.
        """
        event_subsystem: EventSubsystem | None = context.engine.get_subsystem(EventSubsystem)
        if event_subsystem is not None:
            if self._display_create_connection is not None:
                event_subsystem.remove_listener(DisplayCreateEvent, self._display_create_connection)
            if self._display_close_connection is not None:
                event_subsystem.remove_listener(DisplayCloseEvent, self._display_close_connection)

        self._display_create_connection = None
        self._display_close_connection = None

        device: GPUDevice | None = self._device
        try:
            if device is not None:
                self._release_swap_chains_and_device(device)
        finally:
            self._clear_active_state()
            self._render_signal.clear()
            self._context = None

    def attach_display(self, display: Display) -> GPUSwapChain:
        """지정한 창에 스왑 체인을 생성해 등록합니다.

        Args:
            display: 스왑 체인을 연결할 플랫폼 창

        Returns:
            새로 등록한 스왑 체인, 이미 등록되어 있으면 기존 스왑 체인

        Raises:
            RuntimeError: GPU 장치가 아직 생성되지 않았거나 스왑 체인 생성에 실패한 경우
        """
        existing: GPUSwapChain | None = self._swap_chains.get(display.id)
        if existing is not None:
            return existing

        device: GPUDevice = self._require_device()
        swap_chain: GPUSwapChain = device.create_gpu_swap_chain(display)
        self._swap_chains[display.id] = swap_chain
        return swap_chain

    def detach_display(self, display: Display | int) -> bool:
        """지정한 창의 스왑 체인을 해제하고 등록에서 제거합니다.

        Args:
            display: 연결을 해제할 창 객체 또는 식별자

        Returns:
            등록된 스왑 체인을 해제했으면 True, 해당 스왑 체인이 없으면 False

        Raises:
            RuntimeError: 렌더 콜백 실행 중이거나 유휴 대기·해제에 실패한 경우
        """
        # 다른 창의 리소스도 제출 전인 명령 버퍼가 참조하거나 이번 프레임에서 이어 그릴 수 있습니다.
        if self._active_command_buffer is not None:
            raise RuntimeError("렌더 콜백이 실행되는 동안에는 스왑 체인을 해제할 수 없습니다.")

        display_id: int = display.id if isinstance(display, Display) else display
        swap_chain: GPUSwapChain | None = self._swap_chains.get(display_id)
        if swap_chain is None:
            return False

        device: GPUDevice | None = self._device
        if device is not None and device.is_valid:
            device.wait_for_idle()
            swap_chain.release(device)

        self._swap_chains.pop(display_id, None)
        return True

    def has_swap_chain(self, display_id: int) -> bool:
        """지정한 창 식별자에 스왑 체인이 등록되어 있는지 확인합니다.

        Args:
            display_id: 조회할 창 식별자

        Returns:
            스왑 체인이 등록되어 있으면 True, 아니면 False
        """
        return display_id in self._swap_chains

    def add_render_callback(self, callback: Callable[[SystemContext], None]) -> ConnectionID:
        """각 창의 렌더 패스 내부에서 호출할 렌더링 콜백을 등록합니다.

        Args:
            callback: 활성 렌더 패스가 열려 있는 동안 호출될 콜백 함수

        Returns:
            등록한 콜백의 연결 식별자
        """
        return self._render_signal.connect(callback)

    def remove_render_callback(self, connection_id: ConnectionID) -> None:
        """지정한 연결 식별자에 해당하는 렌더링 콜백을 제거합니다.

        Args:
            connection_id: 등록 시 반환받은 연결 식별자
        """
        self._render_signal.disconnect(connection_id)

    def _record_display(
        self,
        context: SystemContext,
        command_buffer: GPUCommandBuffer,
        display_id: int,
        color_target: GPUTarget,
        depth_target: GPUTarget,
    ) -> None:
        with command_buffer.render_pass(
            GPUColorTargetOptions(
                target=color_target,
                load_op=GPULoadOp.CLEAR,
                store_op=GPUStoreOp.STORE,
                clear_color=self._clear_color,
            ),
            GPUDepthStencilTargetOptions(
                target=depth_target,
                load_op=GPULoadOp.CLEAR,
                store_op=GPUStoreOp.DONT_CARE,
                clear_depth=1.0,
            ),
        ) as render_pass:
            self._active_render_display_id = display_id
            self._active_command_buffer = command_buffer
            self._active_render_pass = render_pass
            self._active_color_target = color_target
            self._active_depth_target = depth_target
            try:
                self._render_signal.emit(context)
            finally:
                self._clear_active_state()

    @staticmethod
    def _present_swap_chains(swap_chains: list[GPUSwapChain]) -> None:
        first_error: RuntimeError | None = None
        for swap_chain in swap_chains:
            try:
                swap_chain.present()
            except RuntimeError as error:
                if first_error is None:
                    first_error = error
                else:
                    first_error.add_note(f"다른 창의 표시도 실패했습니다. {error}")

        if first_error is not None:
            raise first_error

    def _on_display_create(self, event: DisplayCreateEvent) -> None:
        if self._device is None or not self._device.is_valid:
            return

        context: SystemContext | None = self._context
        if context is None:
            return

        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        if display_subsystem is None:
            return

        display: Display | None = display_subsystem.find_display_by_id(event.display_id)
        if display is None:
            return

        self.attach_display(display)

    def _on_display_close(self, event: DisplayCloseEvent) -> None:
        self.detach_display(event.display_id)

    def _require_device(self) -> GPUDevice:
        if self._device is None or not self._device.is_valid:
            raise RuntimeError("GPU 장치가 시작되지 않았거나 이미 종료되었습니다.")

        return self._device

    def _attach_existing_displays(self) -> None:
        context: SystemContext | None = self._context
        if context is None:
            return

        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        if display_subsystem is None:
            return

        for display in display_subsystem.displays:
            self.attach_display(display)

    def _release_swap_chains_and_device(self, device: GPUDevice) -> None:
        first_error: BaseException | None = None
        try:
            if device.is_valid:
                try:
                    device.wait_for_idle()
                except BaseException as error:
                    first_error = error

            for display_id in tuple(reversed(self._swap_chains)):
                swap_chain: GPUSwapChain = self._swap_chains.pop(display_id)
                if device.is_valid:
                    try:
                        swap_chain.release(device)
                    except BaseException as error:
                        if first_error is None:
                            first_error = error
        finally:
            device.release()
            if self._device is device:
                self._device = None

        if first_error is not None:
            raise first_error

    def _clear_active_state(self) -> None:
        self._active_render_display_id = None
        self._active_command_buffer = None
        self._active_render_pass = None
        self._active_color_target = None
        self._active_depth_target = None

    def _create_device(self, options: GPUDeviceOptions) -> GPUDevice:
        try:
            if options.debug_mode:
                self._enable_debug()

            adapter: wgpu.GPUAdapter = self._select_adapter(options.driver_name)
            # 장치마다 지원 여부가 다른 기능은 어댑터가 지원할 때만 켭니다.
            features: list[str] = [feature for feature in self._OPTIONAL_FEATURES if feature in adapter.features]
            return GPUDevice(adapter.request_device_sync(required_features=features))
        except RuntimeError as error:
            raise RuntimeError(f"GPU 장치 생성에 실패했습니다. {error}") from error

    def _select_adapter(self, backend_name: str | None) -> wgpu.GPUAdapter:
        adapters: list[wgpu.GPUAdapter] = wgpu.gpu.enumerate_adapters_sync()
        candidates: list[wgpu.GPUAdapter] = [
            adapter for adapter in adapters if backend_name is None or adapter.info["backend_type"] == backend_name
        ]
        if not candidates:
            available: list[str] = sorted({adapter.info["backend_type"] for adapter in adapters})
            raise RuntimeError(f"조건에 맞는 어댑터가 없습니다. 요청: {backend_name or '자동'}, 사용 가능: {available}")

        # 우선순위가 같으면 min이 먼저 나온 항목을 고르므로 wgpu의 백엔드 열거 순서가 유지됩니다.
        return min(candidates, key=self._get_adapter_priority)

    def _get_adapter_priority(self, adapter: wgpu.GPUAdapter) -> int:
        adapter_type: str = adapter.info["adapter_type"]
        return self._ADAPTER_PRIORITIES.get(adapter_type, self._UNKNOWN_ADAPTER_PRIORITY)

    @staticmethod
    @cache
    def _enable_debug() -> None:
        # 검증 플래그는 프로세스 전역 wgpu 인스턴스를 만들 때 한 번만 지정할 수 있어 재호출을 캐시로 막습니다.
        set_instance_extras(flags=("Debug", "Validation"))
