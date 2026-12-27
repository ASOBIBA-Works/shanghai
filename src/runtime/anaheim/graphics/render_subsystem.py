"""GPU 장치와 창별 스왑 체인, 프레임 렌더링 콜백을 관리하는 서브시스템을 제공합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from ..core import EngineSubsystem, SystemStatus
from ..platform import Display, DisplayCloseEvent, DisplayCreateEvent, DisplaySubsystem
from .gpu_device import GPUDevice, GPUDeviceOptions
from .gpu_render_pass import GPUColorTargetInfo, GPUDepthStencilTargetInfo, GPURenderPass
from .gpu_types import GPUColor, GPULoadOp, GPUStoreOp

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..core import SystemContext
    from .gpu_command_buffer import GPUCommandBuffer
    from .gpu_swap_chain import GPUSwapChain
    from .gpu_target import GPUTarget


class RenderSubsystem(EngineSubsystem):
    """GPU 장치 수명, 창별 스왑 체인 관리 및 프레임 렌더링 명령 기록을 제공합니다."""

    def __init__(self) -> None:
        """기본 장치 옵션과 빈 스왑 체인 목록으로 렌더 서브시스템을 초기화합니다."""
        super().__init__(20)
        self._device_options: GPUDeviceOptions = GPUDeviceOptions()
        self._device: GPUDevice | None = None
        self._swap_chains: dict[int, GPUSwapChain] = {}
        self._clear_color: GPUColor = GPUColor(0.0, 0.0, 0.0, 1.0)
        self._render_callbacks: list[Callable[[SystemContext], None]] = []
        self._active_render_display_id: int | None = None
        self._active_command_buffer: GPUCommandBuffer | None = None
        self._active_render_pass: GPURenderPass | None = None
        self._active_target: GPUTarget | None = None

    @property
    def device_options(self) -> GPUDeviceOptions:
        """시작 시 GPU 장치 생성에 사용할 옵션을 반환합니다."""
        return self._device_options

    @device_options.setter
    def device_options(self, value: GPUDeviceOptions) -> None:
        """GPU 장치 생성 옵션을 설정합니다.

        Args:
            value: 적용할 GPU 장치 생성 옵션

        Raises:
            RuntimeError: GPU 장치가 이미 생성된 상태에서 변경하려는 경우
        """
        if self._device is not None:
            raise RuntimeError("GPU 장치가 시작된 뒤에는 장치 옵션을 변경할 수 없습니다.")

        self._device_options = value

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
    def active_target(self) -> GPUTarget | None:
        """현재 렌더링 콜백이 출력하는 스왑 체인 타깃을 반환합니다."""
        return self._active_target

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """엔진이 해당 서브시스템을 초기화할 때 GPU 장치와 기존 창의 스왑 체인을 생성합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            초기화 성공 시 CONTINUE

        Raises:
            RuntimeError: GPU 장치 또는 스왑 체인 생성에 실패한 경우
        """
        self._device = GPUDevice.create(self._device_options)

        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        if display_subsystem is not None:
            for display in display_subsystem.displays:
                self.attach_display(display)

        return SystemStatus.CONTINUE

    @override
    def on_post_tick(self, context: SystemContext) -> SystemStatus:
        """앱 갱신이 끝난 뒤 등록된 각 창에 한 프레임의 렌더링 명령을 기록·제출합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            프레임 제출을 마치면 CONTINUE

        Raises:
            RuntimeError: 명령 버퍼 획득, 타깃 획득, 패스 기록 또는 제출에 실패한 경우

        Note:
            DisplaySubsystem이 닫기 요청 창을 먼저 파괴할 수 있으므로,
            실행 중 창을 닫기 전에는 on_display_close 또는 detach_display를 먼저 호출해야 합니다.
        """
        device: GPUDevice | None = self._device
        if device is None or not self._swap_chains:
            return SystemStatus.CONTINUE

        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        command_buffer: GPUCommandBuffer = device.create_command_buffer()
        acquired_any: bool = False
        try:
            for display_id, swap_chain in tuple(self._swap_chains.items()):
                if display_subsystem is not None:
                    display: Display | None = display_subsystem.find_display_by_id(display_id)
                    if display is None or display.should_close:
                        continue

                target: GPUTarget | None = swap_chain.acquire_target(command_buffer)
                if target is None:
                    continue

                acquired_any = True
                depth_info: GPUDepthStencilTargetInfo | None = (
                    GPUDepthStencilTargetInfo(
                        load_op=GPULoadOp.CLEAR,
                        store_op=GPUStoreOp.DONT_CARE,
                        clear_depth=1.0,
                    )
                    if target.depth_format is not None
                    else None
                )
                render_pass: GPURenderPass = command_buffer.begin_render_pass(
                    GPUColorTargetInfo(
                        target=target,
                        load_op=GPULoadOp.CLEAR,
                        store_op=GPUStoreOp.STORE,
                        clear_color=self._clear_color,
                    ),
                    depth_info,
                )
                self._active_render_display_id = display_id
                self._active_command_buffer = command_buffer
                self._active_render_pass = render_pass
                self._active_target = target
                try:
                    for callback in tuple(self._render_callbacks):
                        callback(context)
                finally:
                    self._clear_active_state()
                    command_buffer.end_pass(render_pass)
        except BaseException:
            if command_buffer.is_valid and not command_buffer.has_active_pass:
                if acquired_any:
                    command_buffer.submit()
                else:
                    command_buffer.cancel()

            raise

        if acquired_any:
            command_buffer.submit()
        else:
            command_buffer.cancel()

        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        """모든 스왑 체인과 GPU 장치를 역순으로 안전하게 해제합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Note:
            초기화 도중 실패한 경우에도 호출되므로 획득한 자원만 해제합니다.
        """
        device: GPUDevice | None = self._device
        if device is not None and device.is_valid:
            device.wait_for_idle()

        try:
            for display_id in tuple(reversed(self._swap_chains)):
                swap_chain: GPUSwapChain = self._swap_chains.pop(display_id)
                swap_chain.close()
        finally:
            self._clear_active_state()
            if device is not None:
                device.close()
                self._device = None

    def attach_display(self, display: Display, *, use_depth: bool = True) -> GPUSwapChain:
        """지정한 창에 스왑 체인을 생성해 등록합니다.

        Args:
            display: 스왑 체인을 연결할 플랫폼 창
            use_depth: 창 크기에 맞춘 깊이 텍스처를 자동 관리할지 여부

        Returns:
            새로 등록한 스왑 체인, 이미 등록되어 있으면 기존 스왑 체인

        Raises:
            RuntimeError: GPU 장치가 아직 생성되지 않았거나 스왑 체인 생성에 실패한 경우
        """
        existing: GPUSwapChain | None = self._swap_chains.get(display.id)
        if existing is not None:
            return existing

        device: GPUDevice = self._require_device()
        swap_chain: GPUSwapChain = device.create_swap_chain(display, use_depth=use_depth)
        self._swap_chains[display.id] = swap_chain
        return swap_chain

    def detach_display(self, display: Display | int) -> bool:
        """지정한 창의 스왑 체인을 해제하고 등록에서 제거합니다.

        Args:
            display: 연결을 해제할 창 객체 또는 식별자

        Returns:
            등록된 스왑 체인을 해제했으면 True, 해당 스왑 체인이 없으면 False

        Raises:
            RuntimeError: 해당 창의 렌더 패스를 기록 중인 경우
        """
        display_id: int = display.id if isinstance(display, Display) else display
        if self._active_render_display_id == display_id:
            raise RuntimeError("렌더 패스를 기록하는 동안에는 해당 창의 스왑 체인을 해제할 수 없습니다.")

        swap_chain: GPUSwapChain | None = self._swap_chains.pop(display_id, None)
        if swap_chain is None:
            return False

        device: GPUDevice | None = self._device
        if device is not None and device.is_valid:
            device.wait_for_idle()

        swap_chain.close()
        return True

    def has_swap_chain(self, display_id: int) -> bool:
        """지정한 창 식별자에 스왑 체인이 등록되어 있는지 확인합니다.

        Args:
            display_id: 조회할 창 식별자

        Returns:
            스왑 체인이 등록되어 있으면 True, 아니면 False
        """
        return display_id in self._swap_chains

    def add_render_callback(self, callback: Callable[[SystemContext], None]) -> None:
        """각 창의 렌더 패스 내부에서 호출할 렌더링 콜백을 등록합니다.

        Args:
            callback: 활성 렌더 패스가 열려 있는 동안 호출될 콜백 함수
        """
        if callback not in self._render_callbacks:
            self._render_callbacks.append(callback)

    def remove_render_callback(self, callback: Callable[[SystemContext], None]) -> None:
        """등록된 렌더링 콜백을 제거합니다.

        Args:
            callback: 제거할 콜백 함수
        """
        if callback in self._render_callbacks:
            self._render_callbacks.remove(callback)

    def on_display_create(self, context: SystemContext, event: DisplayCreateEvent) -> None:
        """새로 생성된 창에 스왑 체인을 연결합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트
            event: 창 생성 이벤트 정보
        """
        display_subsystem: DisplaySubsystem | None = context.engine.get_subsystem(DisplaySubsystem)
        if display_subsystem is None:
            return

        display: Display | None = display_subsystem.find_display_by_id(event.display_id)
        if display is None:
            return

        self.attach_display(display)

    def on_display_close(self, event: DisplayCloseEvent) -> None:
        """닫히는 창의 스왑 체인을 정리합니다.

        Args:
            event: 창 닫힘 이벤트 정보
        """
        self.detach_display(event.display_id)

    def _require_device(self) -> GPUDevice:
        if self._device is None or not self._device.is_valid:
            raise RuntimeError("GPU 장치가 시작되지 않았거나 이미 종료되었습니다.")

        return self._device

    def _clear_active_state(self) -> None:
        self._active_render_display_id = None
        self._active_command_buffer = None
        self._active_render_pass = None
        self._active_target = None
