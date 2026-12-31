"""런타임 루트 함수와 공개 심볼 재노출을 검증합니다."""

from types import ModuleType

import pytest

import shanghai
from shanghai import core, platform


def test_do_something_returns_empty_string() -> None:
    """do_something이 빈 문자열을 반환하는지 검증합니다."""
    result: str = shanghai.do_something()
    assert result == ""


@pytest.mark.parametrize(
    "module",
    [shanghai, core, platform],
    ids=["shanghai", "shanghai.core", "shanghai.platform"],
)
def test_module_all_exports_exist(module: ModuleType) -> None:
    """각 모듈의 __all__에 선언된 공개 심볼이 모두 존재하는지 검증합니다."""
    exported_names: list[str] = list(module.__all__)
    assert exported_names

    for name in exported_names:
        assert hasattr(module, name)
