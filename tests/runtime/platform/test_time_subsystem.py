"""TimeSubsystem의 시간 계산과 App의 고정 갱신 반복을 검증합니다."""

from __future__ import annotations

from typing import override

import pytest

from shanghai.core import App, AppSubsystem, Engine, SystemContext, SystemStatus
from shanghai.platform import TimeSubsystem
from shanghai.platform import _time as time_subsystem_module


class _Clock:
    """테스트가 직접 진행시키는 시계."""

    def __init__(self) -> None:
        self.now: float = 100.0

    def __call__(self) -> float:
        return self.now


class _FixedCounter(AppSubsystem):
    """고정 갱신과 일반 갱신 횟수를 세는 앱 서브시스템."""

    def __init__(self) -> None:
        super().__init__(0)
        self.fixed: int = 0
        self.updates: int = 0
        self.fixed_status: SystemStatus = SystemStatus.CONTINUE

    @override
    def on_startup(self, context: SystemContext) -> SystemStatus:
        return SystemStatus.CONTINUE

    @override
    def on_shutdown(self, context: SystemContext) -> None:
        return None

    @override
    def on_fixed_update(self, context: SystemContext) -> SystemStatus:
        self.fixed += 1
        return self.fixed_status

    @override
    def on_update(self, context: SystemContext) -> SystemStatus:
        self.updates += 1
        return SystemStatus.CONTINUE


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """시간 서브시스템의 시계를 교체합니다."""
    clock: _Clock = _Clock()
    monkeypatch.setattr(time_subsystem_module, "perf_counter", clock)
    return clock


@pytest.fixture
def context() -> SystemContext:
    """시간 서브시스템과 횟수 측정용 앱 서브시스템이 시작된 컨텍스트를 제공합니다."""
    context: SystemContext = SystemContext(Engine(), App())
    context.engine.add_subsystem(TimeSubsystem)
    context.app.add_subsystem(_FixedCounter)
    return context


def _start(context: SystemContext) -> tuple[TimeSubsystem, _FixedCounter]:
    assert context.engine.startup(context) is SystemStatus.CONTINUE
    assert context.app.startup(context) is SystemStatus.CONTINUE
    time: TimeSubsystem | None = context.engine.get_subsystem(TimeSubsystem)
    counter: _FixedCounter | None = context.app.get_subsystem(_FixedCounter)
    assert time is not None
    assert counter is not None
    return time, counter


def test_frame_times_and_scale(clock: _Clock, context: SystemContext) -> None:
    """첫 프레임의 경과 시간은 0이고 이후에는 배율이 적용되는지 검증합니다."""
    time, _ = _start(context)
    clock.now += 3.0
    context.engine.routine(context)
    assert (time.frame_count, time.delta_time, time.total_time) == (1, 0.0, 3.0)

    time.time_scale = 0.5
    clock.now += 0.25
    context.engine.routine(context)
    assert (time.frame_count, time.delta_time, time.unscaled_delta_time) == (2, 0.125, 0.25)
    assert time.fixed_delta_time == pytest.approx(1 / 120)
    assert time.unscaled_fixed_delta_time == pytest.approx(1 / 60)


def test_fixed_update_consumes_accumulated_time(clock: _Clock, context: SystemContext) -> None:
    """누적 시간만큼 고정 갱신을 반복하고 남은 시간은 다음 프레임으로 넘기는지 검증합니다."""
    _, counter = _start(context)
    counts: list[int] = []
    for elapsed in (0.0, 0.010, 0.010, 0.035):
        clock.now += elapsed
        context.engine.routine(context)
        counts.append(counter.fixed)

    assert counts == [0, 0, 1, 3]
    assert counter.updates == 4


def test_fixed_update_is_capped_and_drops_backlog(clock: _Clock, context: SystemContext) -> None:
    """상한을 넘는 누적 시간은 버려서 다음 프레임에 몰리지 않는지 검증합니다."""
    time, counter = _start(context)
    time.max_fixed_steps = 3
    context.engine.routine(context)
    clock.now += 10.0
    context.engine.routine(context)
    assert counter.fixed == 3

    context.engine.routine(context)
    assert counter.fixed == 3


def test_zero_scale_stops_fixed_update(clock: _Clock, context: SystemContext) -> None:
    """배율이 0이면 고정 갱신이 멈추고 정지 중의 시간이 누적되지 않는지 검증합니다."""
    time, counter = _start(context)
    context.engine.routine(context)
    time.time_scale = 0.0
    clock.now += 1.0
    context.engine.routine(context)
    time.time_scale = 1.0
    context.engine.routine(context)
    assert counter.fixed == 0
    assert counter.updates == 3


def test_fixed_update_status_stops_frame(clock: _Clock, context: SystemContext) -> None:
    """고정 갱신이 종료 상태를 반환하면 남은 단계를 실행하지 않는지 검증합니다."""
    _, counter = _start(context)
    context.engine.routine(context)
    counter.fixed_status = SystemStatus.SUCCESS
    clock.now += 0.05
    assert context.engine.routine(context) is SystemStatus.SUCCESS
    assert (counter.fixed, counter.updates) == (1, 1)


def test_shutdown_releases_fixed_step_consumer(clock: _Clock, context: SystemContext) -> None:
    """시간 서브시스템을 종료하면 앱의 고정 갱신이 프레임당 한 번으로 돌아가는지 검증합니다."""
    _, counter = _start(context)
    context.app.routine(context)
    assert counter.fixed == 0

    context.engine.shutdown(context)
    context.app.routine(context)
    assert counter.fixed == 1


def test_invalid_settings_raise() -> None:
    """허용하지 않는 배율과 상한을 거부하는지 검증합니다."""
    time: TimeSubsystem = TimeSubsystem()
    for scale in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="시간 배율"):
            time.time_scale = scale

    with pytest.raises(ValueError, match="상한"):
        time.max_fixed_steps = 0
