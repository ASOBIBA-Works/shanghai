"""
시스템 생명주기 콜백의 처리 결과를 정의합니다.
"""

from enum import Enum


class SystemStatus(Enum):
    """시스템 처리의 종료 여부를 정의합니다."""

    SUCCESS = 0
    """성공으로 종료하는 상태를 의미합니다."""

    FAILURE = 1
    """실패로 종료하는 상태를 의미합니다."""

    CONTINUE = 2
    """처리를 계속하는 상태를 의미합니다."""
