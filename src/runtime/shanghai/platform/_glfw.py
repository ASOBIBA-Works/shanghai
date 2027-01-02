"""GLFW 오류 처리 헬퍼와 스텁 타입 별칭을 제공합니다."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

import glfw

if TYPE_CHECKING:
    # glfw가 공개 타입을 제공하지 않아 스텁의 비공개 별칭을 타입 검사에만 사용합니다.
    from glfw import _GLFWmonitorPointerT, _GLFWvidmodeT, _GLFWwindowPointerT

type GLFWMonitor = _GLFWmonitorPointerT
type GLFWVideoMode = _GLFWvidmodeT
type GLFWWindow = _GLFWwindowPointerT


def _get_glfw_error() -> str:
    code, description = cast(tuple[int, bytes | None], glfw.get_error())
    if not code:
        return ""

    message: str = description.decode("utf-8", errors="replace") if description is not None else ""
    return f"({code:#x}) {message}"


@contextmanager
def _glfw_operation(operation: str) -> Generator[None]:
    glfw.get_error()
    yield

    error: str = _get_glfw_error()
    if error:
        raise RuntimeError(f"{operation}에 실패했습니다. {error}")
