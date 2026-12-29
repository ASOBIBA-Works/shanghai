"""GPU 열거형을 wgpu 문자열로 바꾸는 공용 변환 기능을 제공합니다."""

from __future__ import annotations

from enum import Enum


def enum_to_wgpu[TEnum: Enum](mapping: dict[TEnum, str], member: TEnum) -> str:
    """열거형 값에 대응하는 wgpu 문자열을 반환합니다.

    Args:
        mapping: 열거형 값별 wgpu 문자열 대응표
        member: 변환할 열거형 값

    Returns:
        대응하는 wgpu 문자열

    Raises:
        ValueError: 대응표에 없는 값인 경우
    """
    value: str | None = mapping.get(member)
    if value is None:
        raise ValueError(f"wgpu에서 지원하지 않는 열거형 값입니다: {member}")

    return value
