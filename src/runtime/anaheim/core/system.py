"""
서브시스템의 등록, 조회 및 생명주기 관리를 제공합니다.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from typing import TYPE_CHECKING, ClassVar

from .subsystem import Subsystem
from .system_status import SystemStatus

if TYPE_CHECKING:
    from .system_context import SystemContext


class System[TSubsystem: Subsystem]:
    """서브시스템을 소유하고 우선순위에 따라 실행합니다."""

    _subsystem_base: ClassVar[type[Subsystem]] = Subsystem

    def __init__(self) -> None:
        """서브시스템을 등록할 수 있도록 초기화합니다."""
        self._subsystems: dict[type[TSubsystem], TSubsystem] = {}
        self._is_running = False
        self._is_dispatching = False

    @property
    def is_running(self) -> bool:
        """서브시스템 초기화가 끝나고 실행 중인지 반환합니다."""
        return self._is_running

    @property
    def is_dispatching(self) -> bool:
        """서브시스템 콜백을 처리 중인지 반환합니다."""
        return self._is_dispatching

    def add_subsystem(self, subsystem_type: type[TSubsystem]) -> TSubsystem:
        """시작 전에 지정한 타입의 서브시스템을 등록합니다.

        Args:
            subsystem_type: 인자 없이 생성할 수 있는 서브시스템 타입

        Returns:
            새 서브시스템, 같은 타입이 이미 등록되어 있으면 기존 서브시스템

        Raises:
            RuntimeError: 실행 중이거나 콜백 처리 중에 호출하는 경우
            TypeError: 해당 시스템이 소유할 수 없는 서브시스템 타입인 경우
        """
        if self.is_dispatching:
            raise RuntimeError(
                "서브시스템 콜백을 처리하는 동안에는 새 서브시스템을 등록할 수 없습니다."
            )

        if self.is_running:
            raise RuntimeError("시스템을 실행하는 동안에는 새 서브시스템을 등록할 수 없습니다.")

        if not issubclass(subsystem_type, self._subsystem_base):
            raise TypeError(
                f"{type(self).__name__}에 등록할 수 없는 서브시스템 타입입니다: "
                f"{subsystem_type.__name__}"
            )

        existing = self.get_subsystem(subsystem_type)
        if existing is not None:
            return existing

        subsystem = subsystem_type()
        self._subsystems[subsystem_type] = subsystem
        return subsystem

    def remove_subsystem(self, subsystem_type: type[TSubsystem]) -> None:
        """시작 전에 지정한 타입의 서브시스템을 등록에서 제거합니다.

        Args:
            subsystem_type: 제거할 서브시스템의 정확한 타입

        Raises:
            RuntimeError: 실행 중이거나 콜백 처리 중에 제거하는 경우
        """
        if self.is_dispatching:
            raise RuntimeError(
                "서브시스템 콜백을 처리하는 동안에는 서브시스템을 제거할 수 없습니다."
            )

        if self.is_running:
            raise RuntimeError("시스템을 실행하는 동안에는 서브시스템을 제거할 수 없습니다.")

        self._subsystems.pop(subsystem_type, None)

    def has_subsystem(self, subsystem_type: type[TSubsystem]) -> bool:
        """지정한 타입의 서브시스템이 등록되어 있는지 반환합니다.

        Args:
            subsystem_type: 확인할 서브시스템의 정확한 타입

        Returns:
            해당 타입이 등록되어 있으면 True, 아니면 False
        """
        return subsystem_type in self._subsystems

    def get_subsystem(self, subsystem_type: type[TSubsystem]) -> TSubsystem | None:
        """지정한 타입으로 등록된 서브시스템을 조회합니다.

        Args:
            subsystem_type: 조회할 서브시스템의 정확한 타입

        Returns:
            해당 타입으로 등록된 서브시스템, 없으면 None
        """
        subsystem = self._subsystems.get(subsystem_type)
        if isinstance(subsystem, subsystem_type):
            return subsystem

        return None

    def startup(self, context: SystemContext) -> SystemStatus:
        """서브시스템을 우선순위에 따라 초기화합니다.

        Args:
            context: 콜백에 전달할 실행 컨텍스트

        Returns:
            처음 받은 종료 상태, 모두 초기화했거나 실행 중이면 CONTINUE

        Raises:
            RuntimeError: 콜백 처리 중에 호출하는 경우

        Note:
            도중에 종료 상태가 반환되거나 예외가 발생하면 시작을 시도한 서브시스템을
            역순으로 정리하고 등록은 유지합니다. 우선순위가 같으면 등록 순서를 따릅니다.
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 시스템을 시작할 수 없습니다.")

        if self._is_running:
            return SystemStatus.CONTINUE

        self._is_dispatching = True
        try:
            ordered = sorted(self._subsystems.items(), key=lambda entry: entry[1].priority)
            self._subsystems = dict(ordered)
            with ExitStack() as cleanup:
                for subsystem in self._subsystems.values():
                    cleanup.callback(subsystem.on_shutdown, context)
                    status: SystemStatus = subsystem.on_startup(context)
                    if status is not SystemStatus.CONTINUE:
                        return status

                cleanup.pop_all()
                self._is_running = True
        finally:
            self._is_dispatching = False

        return SystemStatus.CONTINUE

    def routine(self, context: SystemContext) -> SystemStatus:
        """한 프레임의 기본 실행 단계에서 계속 진행 상태를 반환합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            시스템 처리를 계속하는 상태
        """
        return SystemStatus.CONTINUE

    def shutdown(self, context: SystemContext) -> None:
        """시작한 서브시스템을 역순으로 종료하고 등록을 비웁니다.

        Args:
            context: 종료 콜백에 전달할 실행 컨텍스트

        Raises:
            RuntimeError: 콜백 처리 중에 종료하는 경우
        """
        if self.is_dispatching:
            raise RuntimeError("서브시스템 콜백을 처리하는 동안에는 시스템을 종료할 수 없습니다.")

        self._is_dispatching = True
        try:
            if self._is_running:
                with ExitStack() as cleanup:
                    for subsystem in self._subsystems.values():
                        cleanup.callback(subsystem.on_shutdown, context)
        finally:
            self._subsystems.clear()
            self._is_running = False
            self._is_dispatching = False

    def _dispatch[TEntry: Subsystem](
        self,
        context: SystemContext,
        subsystem_type: type[TEntry],
        step: Callable[[TEntry, SystemContext], SystemStatus],
    ) -> SystemStatus:
        """실행 중인 서브시스템에 지정한 단계를 우선순위 순으로 실행합니다.

        Args:
            context: 콜백에 전달할 실행 컨텍스트
            subsystem_type: 실행 단계에 참여할 서브시스템의 기반 타입
            step: 서브시스템과 실행 컨텍스트를 받아 다음 진행 상태를 반환하는 함수

        Returns:
            처음 받은 종료 상태, 모두 실행하면 CONTINUE

        Raises:
            RuntimeError: 시스템이 실행 중이 아니거나 콜백 처리 중인 경우
        """
        if self.is_dispatching:
            raise RuntimeError(
                "서브시스템 콜백을 처리하는 동안에는 실행 단계를 처리할 수 없습니다."
            )

        if not self._is_running:
            raise RuntimeError("서브시스템 실행 단계를 처리하기 전에 시스템을 시작해야 합니다.")

        self._is_dispatching = True
        try:
            for subsystem in self._subsystems.values():
                if not isinstance(subsystem, subsystem_type):
                    continue

                status: SystemStatus = step(subsystem, context)
                if status is not SystemStatus.CONTINUE:
                    return status
        finally:
            self._is_dispatching = False

        return SystemStatus.CONTINUE
