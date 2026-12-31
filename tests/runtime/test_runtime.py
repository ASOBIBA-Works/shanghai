"""공개 패키지의 심볼 재노출을 검증합니다."""

from types import ModuleType

import pytest

from shanghai import core, graphics, platform
from shanghai.graphics import gpu


@pytest.mark.parametrize(
    "module",
    [core, platform, graphics, gpu],
    ids=["shanghai.core", "shanghai.platform", "shanghai.graphics", "shanghai.graphics.gpu"],
)
def test_module_all_exports_exist(module: ModuleType) -> None:
    """각 모듈의 __all__에 선언된 공개 심볼이 모두 존재하는지 검증합니다."""
    exported_names: list[str] = list(module.__all__)
    assert exported_names

    for name in exported_names:
        assert hasattr(module, name)
