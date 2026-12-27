"""SDL3 호출 결과 확인 및 저수준 값 변환 헬퍼를 제공합니다."""

from __future__ import annotations

from . import _sdl3 as SDL


def _to_int(value: int | SDL.CDataInt) -> int:
    if isinstance(value, int):
        return value

    return int(value.value)


def _get_sdl_error() -> str:
    error: bytes | None = SDL.GetError()
    return error.decode("utf-8", errors="replace") if error is not None else ""


def _check_sdl_result(success: bool, operation: str) -> None:
    if success:
        return

    raise RuntimeError(f"{operation}에 실패했습니다. {_get_sdl_error()}")
