"""코어 시그널의 연결, 해제, 발송 및 재진입 안전성을 검증합니다."""

import shanghai
from shanghai.core import ConnectionID, Signal


def test_reexports_match_core_symbols() -> None:
    """루트 패키지에서 재노출된 심볼이 core 모듈과 동일한지 검증합니다."""
    assert shanghai.Signal is Signal
    assert shanghai.ConnectionID is ConnectionID


def test_connect_issues_monotonic_ids() -> None:
    """콜백 연결 시 식별자가 1부터 단조 증가하며 발급되는지 검증합니다."""
    signal: Signal[int] = Signal()
    first_id: ConnectionID = signal.connect(lambda _value: None)
    second_id: ConnectionID = signal.connect(lambda _value: None)
    signal.disconnect(first_id)
    third_id: ConnectionID = signal.connect(lambda _value: None)

    assert (first_id, second_id, third_id) == (1, 2, 3)


def test_emit_with_no_args_and_multiple_args() -> None:
    """무인자 및 다중 인자 발송이 연결 순서대로 전달되는지 검증합니다."""
    no_arg_signal: Signal[()] = Signal()
    calls: list[str] = []
    no_arg_signal.connect(lambda: calls.append("first"))
    no_arg_signal.connect(lambda: calls.append("second"))
    no_arg_signal.emit()
    assert calls == ["first", "second"]

    multi_arg_signal: Signal[int, str, bool] = Signal()
    received: list[tuple[int, str, bool]] = []
    multi_arg_signal.connect(lambda count, name, active: received.append((count, name, active)))
    multi_arg_signal.emit(42, "shanghai", True)
    assert received == [(42, "shanghai", True)]


def test_disconnect_ignores_unknown_and_disconnected_ids() -> None:
    """미등록 식별자 또는 이미 해제된 식별자의 해제가 예외 없이 무시되는지 검증합니다."""
    signal: Signal[int] = Signal()
    received: list[int] = []
    connection_id: ConnectionID = signal.connect(received.append)

    signal.disconnect(999)
    signal.disconnect(connection_id)
    signal.disconnect(connection_id)
    signal.emit(10)
    assert received == []


def test_connect_during_emit_runs_on_next_emit() -> None:
    """발송 도중 연결된 콜백이 현재 순회에는 포함되지 않고 다음 호출부터 실행되는지 검증합니다."""
    signal: Signal[int] = Signal()
    events: list[str] = []
    added: bool = False

    def on_first(value: int) -> None:
        nonlocal added
        events.append(f"first:{value}")
        if not added:
            added = True
            signal.connect(lambda next_value: events.append(f"late:{next_value}"))

    signal.connect(on_first)
    signal.emit(1)
    assert events == ["first:1"]

    events.clear()
    signal.emit(2)
    assert events == ["first:2", "late:2"]


def test_disconnect_other_during_emit_skips_disconnected_callback() -> None:
    """발송 도중 다른 연결을 해제하면 남은 순회에서 해당 콜백이 건너뛰어지는지 검증합니다."""
    signal: Signal[int] = Signal()
    events: list[str] = []
    second_id: ConnectionID = 0

    def on_first(value: int) -> None:
        events.append(f"first:{value}")
        signal.disconnect(second_id)

    signal.connect(on_first)
    second_id = signal.connect(lambda value: events.append(f"second:{value}"))
    signal.connect(lambda value: events.append(f"third:{value}"))

    signal.emit(1)
    assert events == ["first:1", "third:1"]


def test_self_disconnect_during_emit_is_safe() -> None:
    """콜백이 발송 도중 자기 자신을 해제해도 나머지 콜백이 정상 호출되는지 검증합니다."""
    signal: Signal[int] = Signal()
    events: list[str] = []
    self_id: ConnectionID = 0

    def on_self(value: int) -> None:
        events.append(f"self:{value}")
        signal.disconnect(self_id)

    self_id = signal.connect(on_self)
    signal.connect(lambda value: events.append(f"after:{value}"))

    signal.emit(1)
    assert events == ["self:1", "after:1"]

    events.clear()
    signal.emit(2)
    assert events == ["after:2"]


def test_clear_stops_redelivery_and_keeps_id_counter() -> None:
    """전체 초기화 후 기존 콜백이 재호출되지 않고 식별자 카운터가 유지되는지 검증합니다."""
    signal: Signal[int] = Signal()
    events: list[str] = []
    first_id: ConnectionID = signal.connect(lambda value: events.append(f"first:{value}"))
    second_id: ConnectionID = signal.connect(lambda value: events.append(f"second:{value}"))

    signal.clear()
    signal.emit(1)
    assert events == []

    third_id: ConnectionID = signal.connect(lambda value: events.append(f"third:{value}"))
    signal.emit(2)
    assert (first_id, second_id, third_id) == (1, 2, 3)
    assert events == ["third:2"]


def test_clear_during_emit_skips_remaining_callbacks() -> None:
    """발송 도중 전체 초기화를 수행하면 같은 순회의 남은 콜백도 호출되지 않는지 검증합니다."""
    signal: Signal[int] = Signal()
    events: list[str] = []

    def on_first(value: int) -> None:
        events.append(f"first:{value}")
        signal.clear()

    signal.connect(on_first)
    signal.connect(lambda value: events.append(f"second:{value}"))

    signal.emit(1)
    assert events == ["first:1"]
