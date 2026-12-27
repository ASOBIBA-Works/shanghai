"""
연결 식별자 기반의 콜백 등록과 안전한 시그널 발송 기능을 제공합니다.
"""

from collections.abc import Callable
from dataclasses import dataclass

type ConnectionID = int
"""시그널에 연결된 콜백을 구분하는 식별자 타입."""


@dataclass(slots=True)
class _Subscription[*TArgs]:
    """시그널에 연결된 콜백의 식별자, 호출 대상 및 연결 상태를 정의합니다."""

    id: ConnectionID
    """연결을 해제할 때 사용하는 식별자."""

    callback: Callable[[*TArgs], None]
    """시그널 발송 시 호출할 콜백."""

    is_connected: bool = True
    """콜백의 활성 연결 여부."""


class Signal[*TArgs]:
    """연결 식별자 기반의 콜백 등록과 안전한 시그널 발송 기능을 제공합니다."""

    def __init__(self) -> None:
        """빈 연결 목록과 초기 식별자 상태를 준비합니다."""
        self._subscriptions: list[_Subscription[*TArgs]] = []
        self._next_connection_id: ConnectionID = 1

    def connect(self, callback: Callable[[*TArgs], None]) -> ConnectionID:
        """지정한 콜백을 해당 시그널에 연결합니다.

        Args:
            callback: 시그널 발송 시 호출할 콜백

        Returns:
            연결을 해제할 때 사용할 식별자
        """
        connection_id: ConnectionID = self._next_connection_id
        self._next_connection_id += 1
        subscription: _Subscription[*TArgs] = _Subscription(id=connection_id, callback=callback)
        self._subscriptions.append(subscription)
        return connection_id

    def disconnect(self, connection_id: ConnectionID) -> None:
        """지정한 식별자에 해당하는 연결을 해제합니다.

        Args:
            connection_id: 해제할 연결 식별자

        Note:
            등록되지 않은 식별자는 예외 없이 무시합니다.
        """
        for index, subscription in enumerate(self._subscriptions):
            if subscription.id != connection_id:
                continue

            subscription.is_connected = False
            del self._subscriptions[index]
            return

    def emit(self, *args: *TArgs) -> None:
        """연결된 모든 활성 콜백에 지정한 인자를 전달해 호출합니다.

        Args:
            *args: 콜백에 전달할 인자 목록

        Note:
            스냅샷을 순회하며 연결 상태를 확인하므로 호출 도중 콜백이 연결되거나
            해제되어도 현재 순회는 안전하게 유지됩니다.
        """
        snapshot: list[_Subscription[*TArgs]] = self._subscriptions.copy()

        for subscription in snapshot:
            if not subscription.is_connected:
                continue

            subscription.callback(*args)

    def clear(self) -> None:
        """연결된 모든 콜백을 제거합니다."""
        for subscription in self._subscriptions:
            subscription.is_connected = False

        self._subscriptions.clear()
