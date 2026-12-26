"""
실행 중인 엔진과 앱 및 각 서브시스템에 접근할 컨텍스트를 정의합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import App
    from .engine import Engine


@dataclass(frozen=True, slots=True)
class SystemContext:
    """한 번의 실행에서 엔진과 앱 및 각 서브시스템에 접근하는 기능을 제공합니다."""

    engine: Engine
    """앱 실행을 구동하는 엔진."""

    app: App
    """엔진이 구동하는 앱."""
