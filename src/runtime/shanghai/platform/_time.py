"""프레임 시간, 시간 배율 및 고정 갱신 간격 관리를 제공합니다."""

from __future__ import annotations

from math import fmod, isfinite
from time import perf_counter
from typing import TYPE_CHECKING, override

from ..core import EngineSubsystem, SystemStatus

if TYPE_CHECKING:
    from ..core import SystemContext


class TimeSubsystem(EngineSubsystem):
    """프레임 시간, 시간 배율 및 고정 갱신 누적 시간을 제공합니다."""

    def __init__(self) -> None:
        """기본 배율과 초당 60회의 고정 갱신 간격으로 초기화합니다."""
        super().__init__(0)
        self._start_time: float = 0.0
        self._previous_time: float = 0.0
        self._total_time: float = 0.0
        self._delta_time: float = 0.0
        self._time_scale: float = 1.0
        self._frame_count: int = 0

        self._fixed_delta_time: float = 1.0 / 60.0
        self._fixed_accumulator: float = 0.0
        self._max_fixed_steps: int = 5
        self._fixed_steps: int = 0

    @property
    def total_time(self) -> float:
        """해당 서브시스템을 시작한 뒤 흐른 실제 시간을 초 단위로 반환합니다."""
        return self._total_time

    @property
    def frame_count(self) -> int:
        """해당 서브시스템을 시작한 뒤 처리한 프레임 수를 반환합니다."""
        return self._frame_count

    @property
    def time_scale(self) -> float:
        """프레임 경과 시간에 적용하는 배율을 반환합니다."""
        return self._time_scale

    @time_scale.setter
    def time_scale(self, value: float) -> None:
        if not isfinite(value) or value < 0.0:
            raise ValueError("시간 배율은 0 이상의 유한한 값이어야 합니다.")

        self._time_scale = value

    @property
    def delta_time(self) -> float:
        """시간 배율을 적용한 이번 프레임의 경과 시간을 초 단위로 반환합니다."""
        return self._delta_time * self._time_scale

    @property
    def unscaled_delta_time(self) -> float:
        """시간 배율을 적용하지 않은 이번 프레임의 경과 시간을 초 단위로 반환합니다."""
        return self._delta_time

    @property
    def fixed_delta_time(self) -> float:
        """시간 배율을 적용한 고정 갱신 한 단계의 간격을 초 단위로 반환합니다."""
        return self._fixed_delta_time * self._time_scale

    @property
    def unscaled_fixed_delta_time(self) -> float:
        """시간 배율을 적용하지 않은 고정 갱신 한 단계의 간격을 초 단위로 반환합니다."""
        return self._fixed_delta_time

    @property
    def max_fixed_steps(self) -> int:
        """한 프레임에서 실행할 고정 갱신 횟수의 상한을 반환합니다."""
        return self._max_fixed_steps

    @max_fixed_steps.setter
    def max_fixed_steps(self, value: int) -> None:
        if value < 1:
            raise ValueError("고정 갱신 횟수의 상한은 1 이상이어야 합니다.")

        self._max_fixed_steps = value

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        """엔진이 해당 서브시스템을 초기화할 때 호출됩니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태
        """
        self._start_time = perf_counter()
        self._previous_time = self._start_time
        self._total_time = 0.0
        self._delta_time = 0.0
        self._frame_count = 0
        self._fixed_accumulator = 0.0
        self._fixed_steps = 0
        context.app.set_fixed_step_consumer(self._consume_fixed_step)
        return SystemStatus.CONTINUE

    @override
    def on_pre_tick(self, context: SystemContext) -> SystemStatus:
        """프레임의 엔진 처리 시작 시 경과 시간과 고정 갱신 누적 시간을 갱신합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트

        Returns:
            계속 진행 상태
        """
        now: float = perf_counter()
        self._delta_time = now - self._previous_time if self._frame_count > 0 else 0.0
        self._total_time = now - self._start_time
        self._previous_time = now
        self._frame_count += 1

        if self._time_scale > 0.0:
            self._fixed_accumulator += self._delta_time

        self._fixed_steps = 0
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        """엔진이 해당 서브시스템을 종료할 때 앱의 고정 갱신 콜백을 해제합니다.

        Args:
            context: 실행 중인 엔진과 앱에 접근할 컨텍스트
        """
        context.app.set_fixed_step_consumer(None)

    def _consume_fixed_step(self) -> bool:
        if self._time_scale <= 0.0:
            return False

        if self._fixed_steps >= self._max_fixed_steps:
            self._fixed_accumulator = fmod(self._fixed_accumulator, self._fixed_delta_time)
            return False

        if self._fixed_accumulator < self._fixed_delta_time:
            return False

        self._fixed_accumulator -= self._fixed_delta_time
        self._fixed_steps += 1
        return True
