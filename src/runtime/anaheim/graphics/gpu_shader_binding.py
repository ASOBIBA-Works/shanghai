"""WGSL 소스의 리소스 선언을 해석해 파이프라인 바인딩 배치를 정의합니다."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Final

import wgpu

if TYPE_CHECKING:
    from collections.abc import Iterable

VERTEX_RESOURCE_GROUP: Final[int] = 0
"""정점 셰이더의 읽기 전용 리소스 그룹 번호."""

VERTEX_UNIFORM_GROUP: Final[int] = 1
"""정점 셰이더의 유니폼 그룹 번호."""

FRAGMENT_RESOURCE_GROUP: Final[int] = 2
"""프래그먼트 셰이더의 읽기 전용 리소스 그룹 번호."""

FRAGMENT_UNIFORM_GROUP: Final[int] = 3
"""프래그먼트 셰이더의 유니폼 그룹 번호."""

COMPUTE_RESOURCE_GROUP: Final[int] = 0
"""컴퓨트 셰이더의 읽기 전용 리소스 그룹 번호."""

COMPUTE_READ_WRITE_GROUP: Final[int] = 1
"""컴퓨트 셰이더의 읽기/쓰기 저장 버퍼 그룹 번호."""

COMPUTE_UNIFORM_GROUP: Final[int] = 2
"""컴퓨트 셰이더의 유니폼 그룹 번호."""

MAX_SAMPLER_SLOTS: Final[int] = 16
"""셰이더 단계 하나에서 사용할 수 있는 텍스처·샘플러 슬롯 수."""

MAX_UNIFORM_SLOTS: Final[int] = 4
"""셰이더 단계 하나에서 사용할 수 있는 유니폼 슬롯 수."""

STORAGE_BINDING_OFFSET: Final[int] = MAX_SAMPLER_SLOTS * 2
"""읽기 전용 리소스 그룹에서 저장 버퍼 슬롯 0번에 해당하는 바인딩 번호."""


class GPUShaderBindingKind(Enum):
    """셰이더가 선언한 리소스의 종류를 정의합니다."""

    UNIFORM = auto()
    """유니폼 버퍼를 의미합니다."""

    READ_ONLY_STORAGE = auto()
    """읽기 전용 저장 버퍼를 의미합니다."""

    STORAGE = auto()
    """읽기/쓰기 저장 버퍼를 의미합니다."""

    TEXTURE = auto()
    """샘플링 텍스처를 의미합니다."""

    SAMPLER = auto()
    """텍스처 샘플러를 의미합니다."""


@dataclass(frozen=True, slots=True)
class GPUShaderBinding:
    """셰이더가 선언한 리소스 바인딩 하나를 정의합니다."""

    group: int
    """바인딩 그룹 번호."""

    binding: int
    """그룹 안의 바인딩 번호."""

    kind: GPUShaderBindingKind
    """리소스 종류."""

    sample_type: str = "float"
    """텍스처에서 읽는 값의 유형."""

    view_dimension: str = "2d"
    """텍스처를 해석하는 차원."""

    @property
    def description(self) -> str:
        """오류 메시지에 사용할 슬롯 설명을 반환합니다."""
        if self.kind is GPUShaderBindingKind.UNIFORM:
            return f"유니폼 슬롯 {self.binding}"

        if self.kind is GPUShaderBindingKind.STORAGE:
            return f"읽기/쓰기 저장 버퍼 슬롯 {self.binding}"

        if self.kind is GPUShaderBindingKind.READ_ONLY_STORAGE:
            return f"읽기 전용 저장 버퍼 슬롯 {self.binding - STORAGE_BINDING_OFFSET}"

        return f"텍스처·샘플러 슬롯 {self.binding // 2}"

    def to_layout_entry(self, visibility: int) -> wgpu.BindGroupLayoutEntry:
        """해당 바인딩에 대응하는 wgpu 레이아웃 항목을 만듭니다.

        Args:
            visibility: 리소스를 사용할 wgpu 셰이더 단계 플래그

        Returns:
            바인딩 그룹 레이아웃 생성에 사용할 항목
        """
        entry: wgpu.BindGroupLayoutEntry = wgpu.BindGroupLayoutEntry(binding=self.binding, visibility=visibility)
        match self.kind:
            case GPUShaderBindingKind.UNIFORM:
                # 유니폼을 바꿀 때마다 바인딩 그룹을 새로 만들지 않도록 위치만 동적으로 지정합니다.
                entry.buffer = wgpu.BufferBindingLayout(type="uniform", has_dynamic_offset=True)
            case GPUShaderBindingKind.READ_ONLY_STORAGE:
                entry.buffer = wgpu.BufferBindingLayout(type="read-only-storage")
            case GPUShaderBindingKind.STORAGE:
                entry.buffer = wgpu.BufferBindingLayout(type="storage")
            case GPUShaderBindingKind.SAMPLER:
                entry.sampler = wgpu.SamplerBindingLayout(type="filtering")
            case GPUShaderBindingKind.TEXTURE:
                entry.texture = wgpu.TextureBindingLayout(
                    sample_type=self.sample_type, view_dimension=self.view_dimension
                )

        return entry


@dataclass(frozen=True, slots=True)
class GPUShaderBindingRules:
    """셰이더 단계가 사용할 수 있는 그룹 배치를 정의합니다."""

    resource_group: int
    """읽기 전용 리소스 그룹 번호."""

    uniform_group: int
    """유니폼 그룹 번호."""

    read_write_group: int | None = None
    """읽기/쓰기 저장 버퍼 그룹 번호, 지원하지 않는 단계이면 None."""

    allow_textures: bool = False
    """텍스처와 샘플러를 바인딩할 수 있는지 여부."""

    group_count: int = 4
    """소스 전체에서 사용할 수 있는 그룹 수."""

    def owns(self, group: int) -> bool:
        """지정한 그룹이 해당 셰이더 단계에 속하는지 반환합니다.

        Args:
            group: 확인할 그룹 번호

        Returns:
            해당 단계가 사용하는 그룹이면 True, 아니면 False
        """
        return group in (self.resource_group, self.uniform_group, self.read_write_group)

    def accepts(self, binding: GPUShaderBinding) -> bool:
        """선언한 리소스가 그룹과 바인딩 번호 배치에 맞는지 확인합니다.

        Args:
            binding: 확인할 리소스 바인딩

        Returns:
            배치 규칙에 맞으면 True, 아니면 False
        """
        number: int = binding.binding
        if binding.group == self.uniform_group:
            return binding.kind is GPUShaderBindingKind.UNIFORM and number < MAX_UNIFORM_SLOTS

        if binding.group == self.read_write_group:
            return binding.kind is GPUShaderBindingKind.STORAGE

        if binding.kind is GPUShaderBindingKind.READ_ONLY_STORAGE:
            return number >= STORAGE_BINDING_OFFSET

        if not self.allow_textures or number >= STORAGE_BINDING_OFFSET:
            return False

        expected: GPUShaderBindingKind = (
            GPUShaderBindingKind.TEXTURE if number % 2 == 0 else GPUShaderBindingKind.SAMPLER
        )
        return binding.kind is expected


VERTEX_BINDING_RULES: Final[GPUShaderBindingRules] = GPUShaderBindingRules(VERTEX_RESOURCE_GROUP, VERTEX_UNIFORM_GROUP)
"""정점 셰이더의 바인딩 배치 규칙."""

FRAGMENT_BINDING_RULES: Final[GPUShaderBindingRules] = GPUShaderBindingRules(
    FRAGMENT_RESOURCE_GROUP, FRAGMENT_UNIFORM_GROUP, allow_textures=True
)
"""프래그먼트 셰이더의 바인딩 배치 규칙."""

COMPUTE_BINDING_RULES: Final[GPUShaderBindingRules] = GPUShaderBindingRules(
    COMPUTE_RESOURCE_GROUP, COMPUTE_UNIFORM_GROUP, COMPUTE_READ_WRITE_GROUP, group_count=3
)
"""컴퓨트 셰이더의 바인딩 배치 규칙."""

_VARIABLE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"((?:@\s*\w+\s*\([^()]*\)\s*)+)var\s*(?:<([^>]*)>)?\s*(\w+)\s*:\s*([^;]+);"
)
_ATTRIBUTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"@\s*(\w+)\s*\(\s*([^(),\s]*)\s*,?\s*\)")
_FUNCTION_PATTERN: Final[re.Pattern[str]] = re.compile(r"\bfn\s+(\w+)")
_MEMBER_ACCESS_PATTERN: Final[re.Pattern[str]] = re.compile(r"\.\s*[^\W\d]\w*")
_IDENTIFIER_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?<!\w)[^\W\d]\w*")
_ALIAS_PATTERN: Final[re.Pattern[str]] = re.compile(r"\balias\s+(\w+)\s*=\s*([^;]+);")
_TEXTURE_PATTERN: Final[re.Pattern[str]] = re.compile(r"texture_(2d|2d_array|3d|cube|cube_array)<(f32|i32|u32),?>")
_DEPTH_TEXTURE_PATTERN: Final[re.Pattern[str]] = re.compile(r"texture_depth_(2d|2d_array|cube|cube_array)")
_SAMPLE_TYPES: Final[dict[str, str]] = {"f32": "float", "i32": "sint", "u32": "uint"}
_BUFFER_KINDS: Final[dict[str, GPUShaderBindingKind]] = {
    "uniform": GPUShaderBindingKind.UNIFORM,
    "storage": GPUShaderBindingKind.READ_ONLY_STORAGE,
    "storage,read": GPUShaderBindingKind.READ_ONLY_STORAGE,
    "storage,read_write": GPUShaderBindingKind.STORAGE,
}


def parse_shader_bindings(code: str, rules: GPUShaderBindingRules, entry_point: str) -> tuple[GPUShaderBinding, ...]:
    """WGSL 소스에서 지정한 진입점이 사용하는 리소스 선언을 모읍니다.

    Args:
        code: WGSL 셰이더 소스 코드
        rules: 대상 셰이더 단계의 바인딩 배치 규칙
        entry_point: 리소스 사용 여부를 판단할 진입점 함수 이름

    Returns:
        그룹과 바인딩 번호 순으로 정렬한 리소스 바인딩 목록

    Raises:
        ValueError: 선언을 해석할 수 없거나 배치 규칙에 맞지 않는 경우

    Note:
        진입점과 그 진입점이 호출하는 함수에서 사용하지 않는 선언과 다른 단계에 속한 그룹의 선언은 무시합니다.
        이름으로 사용 여부를 판단하므로 지역 변수가 리소스와 이름이 같으면 해당 리소스도 사용하는 것으로 봅니다.
    """
    source: str = _strip_comments(code)
    aliases: dict[str, str] = {name: "".join(value.split()) for name, value in _ALIAS_PATTERN.findall(source)}
    declarations: list[tuple[str, str, str, str]] = [
        found for found in _VARIABLE_PATTERN.findall(source) if re.search(r"@\s*group\b", found[0])
    ]
    if len(declarations) != len(re.findall(r"@\s*group\b", source)):
        raise ValueError("셰이더 소스에서 해석할 수 없는 @group 선언이 있습니다.")

    used_names: set[str] = _find_names_used_by_entry_point(source, entry_point)
    bindings: dict[tuple[int, int], GPUShaderBinding] = {}
    for attributes, address_space, name, type_name in declarations:
        if name not in used_names:
            continue

        numbers: dict[str, str] = dict(_ATTRIBUTE_PATTERN.findall(attributes))
        group: int = _parse_number(numbers.get("group"), name)
        number: int = _parse_number(numbers.get("binding"), name)
        if group >= rules.group_count:
            raise ValueError(f"셰이더 변수 '{name}'의 그룹 번호는 {rules.group_count}보다 작아야 합니다.")

        if not rules.owns(group):
            continue

        compact_type: str = "".join(type_name.split())
        binding: GPUShaderBinding = _create_binding(
            group, number, name, "".join(address_space.split()).rstrip(","), aliases.get(compact_type, compact_type)
        )
        if not rules.accepts(binding):
            raise ValueError(
                f"셰이더 변수 '{name}'의 종류가 @group({group}) @binding({number}) 위치의 배치 규칙에 맞지 않습니다."
            )

        if bindings.setdefault((group, number), binding) != binding:
            raise ValueError(f"@group({group}) @binding({number})에 서로 다른 리소스가 선언되었습니다.")

    return tuple(bindings[key] for key in sorted(bindings))


def group_shader_bindings(bindings: Iterable[GPUShaderBinding]) -> tuple[tuple[GPUShaderBinding, ...], ...]:
    """리소스 바인딩을 그룹 번호 순서의 목록으로 나눕니다.

    Args:
        bindings: 파이프라인 전체가 사용하는 리소스 바인딩

    Returns:
        0번부터 마지막 사용 그룹까지의 바인딩 목록, 건너뛴 그룹은 빈 목록
    """
    groups: dict[int, list[GPUShaderBinding]] = {}
    for binding in bindings:
        groups.setdefault(binding.group, []).append(binding)

    return tuple(tuple(groups.get(group, ())) for group in range(max(groups, default=-1) + 1))


def _create_binding(group: int, number: int, name: str, address_space: str, type_name: str) -> GPUShaderBinding:
    if address_space:
        kind: GPUShaderBindingKind | None = _BUFFER_KINDS.get(address_space)
        if kind is None:
            raise ValueError(f"셰이더 변수 '{name}'의 주소 공간을 지원하지 않습니다: {address_space}")

        return GPUShaderBinding(group, number, kind)

    if type_name == "sampler":
        return GPUShaderBinding(group, number, GPUShaderBindingKind.SAMPLER)

    texture: re.Match[str] | None = _TEXTURE_PATTERN.fullmatch(type_name)
    if texture is not None:
        dimension: str = texture[1].replace("_", "-")
        return GPUShaderBinding(group, number, GPUShaderBindingKind.TEXTURE, _SAMPLE_TYPES[texture[2]], dimension)

    depth_texture: re.Match[str] | None = _DEPTH_TEXTURE_PATTERN.fullmatch(type_name)
    if depth_texture is not None:
        return GPUShaderBinding(
            group, number, GPUShaderBindingKind.TEXTURE, "depth", depth_texture[1].replace("_", "-")
        )

    raise ValueError(f"셰이더 변수 '{name}'의 리소스 형식을 지원하지 않습니다: {type_name}")


def _find_names_used_by_entry_point(source: str, entry_point: str) -> set[str]:
    # 점과 멤버 이름 사이에는 공백이 올 수 있어 식별자를 모으기 전에 멤버 접근을 통째로 지웁니다.
    source = _MEMBER_ACCESS_PATTERN.sub(" ", source)
    functions: dict[str, set[str]] = {}
    for match in _FUNCTION_PATTERN.finditer(source):
        end: int = _find_function_end(source, match.end())
        functions[match[1]] = set(_IDENTIFIER_PATTERN.findall(source, match.end(), end))

    names: set[str] = set()
    pending: list[str] = [entry_point]
    while pending:
        found: set[str] = functions.get(pending.pop(), set()) - names
        names |= found
        pending.extend(found & functions.keys())

    return names


def _find_function_end(source: str, start: int) -> int:
    depth: int = 0
    for match in re.finditer(r"[{}]", source[start:]):
        depth += 1 if match[0] == "{" else -1
        if depth == 0:
            return start + match.end()

    return len(source)


def _parse_number(value: str | None, name: str) -> int:
    match: re.Match[str] | None = re.fullmatch(r"(0[xX][0-9a-fA-F]+|\d+)[iu]?", value or "")
    if match is None:
        raise ValueError(f"셰이더 변수 '{name}'의 @group과 @binding에는 정수 리터럴만 사용할 수 있습니다.")

    return int(match[1], 0)


def _strip_comments(code: str) -> str:
    # WGSL의 블록 주석은 중첩될 수 있어 정규식 하나로 제거할 수 없습니다.
    parts: list[str] = []
    start: int = 0
    depth: int = 0
    in_line_comment: bool = False
    for match in re.finditer(r"//|/\*|\*/|\n", code):
        token: str = match[0]
        if in_line_comment:
            if token == "\n":
                in_line_comment = False
                start = match.start()

            continue

        if token == "/*" or (token == "//" and depth == 0):
            if depth == 0:
                parts.append(code[start : match.start()])

            in_line_comment = token == "//"
            depth += token == "/*"
        elif token == "*/" and depth > 0:
            depth -= 1
            if depth == 0:
                parts.append(" ")
                start = match.end()

    if depth == 0 and not in_line_comment:
        parts.append(code[start:])

    return "".join(parts)
