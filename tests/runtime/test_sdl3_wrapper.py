"""SDL3 지연 로드 경계 모듈의 이름 매핑과 캐싱 동작을 검증합니다."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from anaheim._dependencies import _sdl3


def test_unknown_sdl_name_raises_attribute_error() -> None:
    """허용되지 않은 SDL 속성 접근 시 AttributeError가 발생하는지 검증합니다."""
    with pytest.raises(AttributeError, match="지원하지 않는 SDL3 이름"):
        _ = cast(Any, _sdl3).NOT_A_VALID_SYMBOL


def test_getattr_maps_create_event_and_sdl_names_with_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    """CreateEvent 및 _SDL_NAMES 매핑과 모듈 전역 캐싱 동작을 검증합니다."""
    sentinel_event: object = object()
    sentinel_init: object = object()
    mock_module: SimpleNamespace = SimpleNamespace(SDL_Event=sentinel_event, SDL_INIT_VIDEO=sentinel_init)
    load_calls: int = 0

    def _mock_load() -> SimpleNamespace:
        nonlocal load_calls
        load_calls += 1
        return mock_module

    monkeypatch.setattr(_sdl3, "_load", _mock_load)
    saved_event: object | None = _sdl3.__dict__.pop("CreateEvent", None)
    saved_init: object | None = _sdl3.__dict__.pop("INIT_VIDEO", None)

    try:
        assert cast(Any, _sdl3).CreateEvent is sentinel_event
        assert cast(Any, _sdl3).INIT_VIDEO is sentinel_init
        assert _sdl3.__dict__["CreateEvent"] is sentinel_event
        assert _sdl3.__dict__["INIT_VIDEO"] is sentinel_init
        assert load_calls == 2

        # 캐시된 이름은 __getattr__를 다시 거치지 않고 전역 딕셔너리에서 바로 반환됩니다.
        assert cast(Any, _sdl3).CreateEvent is sentinel_event
        assert load_calls == 2
    finally:
        _sdl3.__dict__.pop("CreateEvent", None)
        _sdl3.__dict__.pop("INIT_VIDEO", None)
        if saved_event is not None:
            _sdl3.__dict__["CreateEvent"] = saved_event
        if saved_init is not None:
            _sdl3.__dict__["INIT_VIDEO"] = saved_init
