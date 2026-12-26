"""런타임이 사용하는 외부 저수준 의존성의 내부 경계 모듈을 모읍니다."""

from . import _sdl3 as SDL

__all__ = ["SDL"]
