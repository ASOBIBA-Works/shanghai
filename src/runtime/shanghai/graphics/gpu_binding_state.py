"""패스에서 사용하는 리소스 바인딩 상태와 유니폼 메모리를 관리합니다."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Final

import wgpu

from .gpu_shader_binding import MAX_UNIFORM_SLOTS, GPUShaderBinding, GPUShaderBindingKind, group_shader_bindings

if TYPE_CHECKING:
    from collections.abc import Iterable

type _NativeResource = wgpu.GPUBuffer | wgpu.GPUSampler | wgpu.GPUTextureView

_UNIFORM_CHUNK_SIZE: Final[int] = 256 * 1024
"""한 번에 할당하는 유니폼 버퍼의 바이트 크기."""


@dataclass(slots=True, eq=False)
class GPUUniformChunk:
    """유니폼 데이터를 모아 한 번에 전송하는 메모리 구획을 정의합니다."""

    buffer: wgpu.GPUBuffer
    """셰이더가 읽을 wgpu 버퍼."""

    data: bytearray = field(default_factory=lambda: bytearray(_UNIFORM_CHUNK_SIZE))
    """제출할 때 버퍼로 보낼 데이터."""

    used: int = 0
    """사용한 바이트 수."""


@dataclass(frozen=True, slots=True)
class GPUUniformRange:
    """기록한 유니폼 데이터의 위치를 정의합니다."""

    buffer: wgpu.GPUBuffer
    """데이터가 저장될 wgpu 버퍼."""

    offset: int
    """버퍼 시작 기준 바이트 오프셋."""

    size: int
    """셰이더에 노출할 바이트 크기."""


@dataclass(frozen=True, slots=True, eq=False)
class GPUPipelineBindingLayout:
    """파이프라인이 사용하는 그룹별 바인딩 배치를 정의합니다."""

    handle: wgpu.GPUPipelineLayout
    """wgpu 파이프라인 레이아웃."""

    groups: tuple[tuple[GPUShaderBinding, ...], ...]
    """그룹 번호 순서의 리소스 바인딩 목록."""

    group_layouts: tuple[wgpu.GPUBindGroupLayout, ...]
    """그룹 번호 순서의 wgpu 그룹 레이아웃."""


class GPUBindingPool:
    """장치가 공유하는 바인딩 레이아웃과 유니폼 버퍼의 재사용을 제공합니다."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        """재사용할 항목이 없는 상태로 초기화합니다.

        Args:
            device: 레이아웃과 버퍼를 생성할 wgpu 장치
        """
        self._device: wgpu.GPUDevice = device
        self._uniform_alignment: int = device.limits["min-uniform-buffer-offset-alignment"]
        self._max_uniform_size: int = min(_UNIFORM_CHUNK_SIZE, device.limits["max-uniform-buffer-binding-size"])
        self._group_layouts: dict[tuple[int, tuple[GPUShaderBinding, ...]], wgpu.GPUBindGroupLayout] = {}
        self._uniform_groups: dict[tuple[object, ...], wgpu.GPUBindGroup] = {}
        self._chunks: list[GPUUniformChunk] = []
        self._free_chunks: list[GPUUniformChunk] = []

    @property
    def uniform_alignment(self) -> int:
        """유니폼 데이터의 시작 위치에 필요한 바이트 정렬을 반환합니다."""
        return self._uniform_alignment

    @property
    def max_uniform_size(self) -> int:
        """유니폼 슬롯 하나에 전달할 수 있는 최대 바이트 크기를 반환합니다."""
        return self._max_uniform_size

    def create_layout(self, stages: Iterable[tuple[int, tuple[GPUShaderBinding, ...]]]) -> GPUPipelineBindingLayout:
        """셰이더 단계별 리소스 선언으로 파이프라인 레이아웃을 만듭니다.

        Args:
            stages: (wgpu 셰이더 단계 플래그, 해당 단계의 리소스 바인딩) 목록

        Returns:
            파이프라인 생성과 바인딩에 사용할 레이아웃

        Raises:
            wgpu.GPUError: 네이티브 레이아웃 생성에 실패한 경우
        """
        # 그룹마다 사용하는 셰이더 단계가 하나로 정해져 있습니다.
        visibilities: dict[int, int] = {}
        bindings: list[GPUShaderBinding] = []
        for visibility, stage_bindings in stages:
            bindings.extend(stage_bindings)
            visibilities.update((binding.group, visibility) for binding in stage_bindings)

        groups: tuple[tuple[GPUShaderBinding, ...], ...] = group_shader_bindings(bindings)
        group_layouts: tuple[wgpu.GPUBindGroupLayout, ...] = tuple(
            self._get_group_layout(visibilities.get(group, 0), entries) for group, entries in enumerate(groups)
        )
        handle: wgpu.GPUPipelineLayout = self._device.create_pipeline_layout(bind_group_layouts=group_layouts)
        return GPUPipelineBindingLayout(handle, groups, group_layouts)

    def create_bind_group(
        self,
        layout: wgpu.GPUBindGroupLayout,
        resources: Iterable[tuple[int, _NativeResource | wgpu.BufferBinding]],
    ) -> wgpu.GPUBindGroup:
        """지정한 리소스로 바인딩 그룹을 만듭니다.

        Args:
            layout: 바인딩 그룹이 따를 레이아웃
            resources: (바인딩 번호, wgpu 리소스) 목록

        Returns:
            생성된 바인딩 그룹

        Raises:
            RuntimeError: 리소스의 용도나 형식이 셰이더 선언과 맞지 않는 경우
        """
        try:
            return self._device.create_bind_group(
                layout=layout,
                entries=[wgpu.BindGroupEntry(binding=number, resource=resource) for number, resource in resources],
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"GPU 리소스 바인딩에 실패했습니다. {error}") from error

    def get_uniform_group(
        self, layout: wgpu.GPUBindGroupLayout, ranges: tuple[tuple[int, GPUUniformRange], ...]
    ) -> wgpu.GPUBindGroup:
        """유니폼 버퍼를 연결한 바인딩 그룹을 재사용하거나 새로 만듭니다.

        Args:
            layout: 바인딩 그룹이 따를 레이아웃
            ranges: (바인딩 번호, 유니폼 데이터 위치) 목록

        Returns:
            동적 오프셋으로 위치를 지정할 바인딩 그룹

        Raises:
            RuntimeError: 바인딩 그룹 생성에 실패한 경우
        """
        key: tuple[object, ...] = (layout, *((number, item.buffer, item.size) for number, item in ranges))
        group: wgpu.GPUBindGroup | None = self._uniform_groups.get(key)
        if group is None:
            group = self.create_bind_group(
                layout,
                [(number, wgpu.BufferBinding(buffer=item.buffer, offset=0, size=item.size)) for number, item in ranges],
            )
            self._uniform_groups[key] = group

        return group

    def acquire_chunk(self) -> GPUUniformChunk:
        """비어 있는 유니폼 메모리 구획을 가져옵니다.

        Returns:
            사용할 수 있는 유니폼 메모리 구획

        Raises:
            RuntimeError: 새 유니폼 버퍼 생성에 실패한 경우
        """
        if self._free_chunks:
            return self._free_chunks.pop()

        try:
            buffer: wgpu.GPUBuffer = self._device.create_buffer(
                size=_UNIFORM_CHUNK_SIZE, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            )
        except wgpu.GPUError as error:
            raise RuntimeError(f"유니폼 버퍼 생성에 실패했습니다. {error}") from error

        chunk: GPUUniformChunk = GPUUniformChunk(buffer)
        self._chunks.append(chunk)
        return chunk

    def recycle_chunks(self, chunks: Iterable[GPUUniformChunk]) -> None:
        """사용이 끝난 유니폼 메모리 구획을 돌려받습니다.

        Args:
            chunks: 제출하거나 취소한 명령 버퍼가 사용한 구획 목록
        """
        for chunk in chunks:
            chunk.used = 0
            self._free_chunks.append(chunk)

    def release(self) -> None:
        """보관 중인 레이아웃과 유니폼 버퍼를 모두 해제합니다."""
        self._uniform_groups.clear()
        self._group_layouts.clear()
        self._free_chunks.clear()
        for chunk in self._chunks:
            chunk.buffer.destroy()

        self._chunks.clear()

    def _get_group_layout(self, visibility: int, bindings: tuple[GPUShaderBinding, ...]) -> wgpu.GPUBindGroupLayout:
        key: tuple[int, tuple[GPUShaderBinding, ...]] = (visibility, bindings)
        layout: wgpu.GPUBindGroupLayout | None = self._group_layouts.get(key)
        if layout is None:
            layout = self._device.create_bind_group_layout(
                entries=[binding.to_layout_entry(visibility) for binding in bindings]
            )
            self._group_layouts[key] = layout

        return layout


class GPUUniformStream:
    """명령 버퍼 하나에서 사용하는 유니폼 데이터의 기록과 전송을 제공합니다."""

    _UNIFORM_SIZE_ALIGNMENT: ClassVar[int] = 16
    """WGSL 유니폼 구조체 크기에 맞춰 데이터 끝을 채우는 바이트 정렬."""

    def __init__(self, pool: GPUBindingPool) -> None:
        """기록한 데이터가 없는 상태로 초기화합니다.

        Args:
            pool: 유니폼 메모리를 빌려 올 장치 공유 풀
        """
        self._pool: GPUBindingPool = pool
        self._chunks: list[GPUUniformChunk] = []
        self._ranges: dict[tuple[int, int], GPUUniformRange] = {}

    @property
    def pool(self) -> GPUBindingPool:
        """유니폼 메모리를 빌려 온 장치 공유 풀을 반환합니다."""
        return self._pool

    def push(self, group: int, slot: int, data: bytes) -> None:
        """지정한 유니폼 슬롯에 새 데이터를 기록합니다.

        Args:
            group: 유니폼 그룹 번호
            slot: 유니폼 슬롯 번호
            data: 셰이더에 전달할 바이트 데이터

        Raises:
            ValueError: 슬롯 번호나 데이터 크기가 유효하지 않은 경우
            RuntimeError: 유니폼 버퍼 생성에 실패한 경우
        """
        if not 0 <= slot < MAX_UNIFORM_SLOTS:
            raise ValueError(f"유니폼 슬롯 번호는 0 이상 {MAX_UNIFORM_SLOTS} 미만이어야 합니다.")

        if not data:
            raise ValueError("유니폼 데이터가 비어 있습니다.")

        max_size: int = self._pool.max_uniform_size
        if len(data) > max_size:
            raise ValueError(f"유니폼 데이터는 {max_size}바이트를 넘을 수 없습니다.")

        size: int = -(-len(data) // self._UNIFORM_SIZE_ALIGNMENT) * self._UNIFORM_SIZE_ALIGNMENT
        alignment: int = self._pool.uniform_alignment
        if not self._chunks or self._chunks[-1].used + size > _UNIFORM_CHUNK_SIZE:
            self._chunks.append(self._pool.acquire_chunk())

        chunk: GPUUniformChunk = self._chunks[-1]
        offset: int = chunk.used
        chunk.data[offset : offset + size] = data.ljust(size, b"\0")
        chunk.used = -(-(offset + size) // alignment) * alignment
        self._ranges[group, slot] = GPUUniformRange(chunk.buffer, offset, size)

    def find_range_by_slot(self, group: int, slot: int) -> GPUUniformRange | None:
        """지정한 슬롯에 마지막으로 기록한 데이터의 위치를 찾습니다.

        Args:
            group: 유니폼 그룹 번호
            slot: 유니폼 슬롯 번호

        Returns:
            마지막으로 기록한 데이터의 위치, 기록한 적이 없으면 None
        """
        return self._ranges.get((group, slot))

    def flush(self, queue: wgpu.GPUQueue) -> None:
        """기록한 데이터를 GPU 버퍼로 전송합니다.

        Args:
            queue: 명령을 제출할 wgpu 큐

        Note:
            유니폼을 사용하는 명령 버퍼를 제출하기 직전에 호출해야 합니다.
        """
        for chunk in self._chunks:
            queue.write_buffer(chunk.buffer, 0, memoryview(chunk.data)[: min(chunk.used, _UNIFORM_CHUNK_SIZE)])

    def release(self) -> None:
        """빌려 온 유니폼 메모리를 풀에 돌려줍니다.

        Note:
            큐에 쓴 순서대로 GPU에 반영되므로 제출한 뒤에는 실행 완료를 기다리지 않고 돌려줄 수 있습니다.
        """
        self._pool.recycle_chunks(self._chunks)
        self._chunks = []
        self._ranges.clear()


class GPUBindingState:
    """패스 하나에서 바인딩한 리소스를 추적하고 그리기 직전에 적용합니다."""

    def __init__(self, uniforms: GPUUniformStream) -> None:
        """바인딩한 리소스가 없는 상태로 초기화합니다.

        Args:
            uniforms: 소속 명령 버퍼의 유니폼 데이터
        """
        self._uniforms: GPUUniformStream = uniforms
        self._layout: GPUPipelineBindingLayout | None = None
        self._resources: dict[tuple[int, int], _NativeResource] = {}
        self._groups: dict[tuple[object, ...], wgpu.GPUBindGroup] = {}
        self._dirty_groups: set[int] = set()

    @property
    def has_pipeline(self) -> bool:
        """파이프라인이 바인딩되었는지 반환합니다."""
        return self._layout is not None

    def set_layout(self, layout: GPUPipelineBindingLayout) -> None:
        """이후 명령에서 사용할 파이프라인의 바인딩 배치를 지정합니다.

        Args:
            layout: 바인딩한 파이프라인의 레이아웃
        """
        if self._layout is layout:
            return

        self._layout = layout
        self._dirty_groups.update(range(len(layout.groups)))

    def set_resource(self, group: int, number: int, resource: _NativeResource) -> None:
        """지정한 위치에 리소스를 바인딩합니다.

        Args:
            group: 그룹 번호
            number: 그룹 안의 바인딩 번호
            resource: 바인딩할 wgpu 리소스
        """
        self._resources[group, number] = resource
        self._dirty_groups.add(group)

    def push_uniform(self, group: int, slot: int, data: bytes) -> None:
        """지정한 유니폼 슬롯에 새 데이터를 전달합니다.

        Args:
            group: 유니폼 그룹 번호
            slot: 유니폼 슬롯 번호
            data: 셰이더에 전달할 바이트 데이터

        Raises:
            ValueError: 슬롯 번호나 데이터 크기가 유효하지 않은 경우
            RuntimeError: 유니폼 버퍼 생성에 실패한 경우
        """
        self._uniforms.push(group, slot, data)
        self._dirty_groups.add(group)

    def apply(self, encoder: wgpu.GPURenderPassEncoder | wgpu.GPUComputePassEncoder) -> None:
        """변경된 바인딩 그룹을 네이티브 패스에 적용합니다.

        Args:
            encoder: 바인딩을 적용할 wgpu 패스 인코더

        Raises:
            RuntimeError: 셰이더가 사용하는 리소스가 바인딩되지 않았거나 종류가 맞지 않는 경우
        """
        layout: GPUPipelineBindingLayout | None = self._layout
        if layout is None or not self._dirty_groups:
            return

        for group, bindings in enumerate(layout.groups):
            if group not in self._dirty_groups:
                continue

            if bindings and bindings[0].kind is GPUShaderBindingKind.UNIFORM:
                self._apply_uniforms(encoder, group, bindings, layout.group_layouts[group])
            else:
                self._apply_resources(encoder, group, bindings, layout.group_layouts[group])

        self._dirty_groups.clear()

    def _apply_uniforms(
        self,
        encoder: wgpu.GPURenderPassEncoder | wgpu.GPUComputePassEncoder,
        group: int,
        bindings: tuple[GPUShaderBinding, ...],
        layout: wgpu.GPUBindGroupLayout,
    ) -> None:
        ranges: list[tuple[int, GPUUniformRange]] = []
        for binding in bindings:
            item: GPUUniformRange | None = self._uniforms.find_range_by_slot(group, binding.binding)
            if item is None:
                raise RuntimeError(f"셰이더가 사용하는 {binding.description}에 데이터를 전달하지 않았습니다.")

            ranges.append((binding.binding, item))

        native_group: wgpu.GPUBindGroup = self._uniforms.pool.get_uniform_group(layout, tuple(ranges))
        encoder.set_bind_group(group, native_group, [item.offset for _number, item in ranges])

    def _apply_resources(
        self,
        encoder: wgpu.GPURenderPassEncoder | wgpu.GPUComputePassEncoder,
        group: int,
        bindings: tuple[GPUShaderBinding, ...],
        layout: wgpu.GPUBindGroupLayout,
    ) -> None:
        resources: list[tuple[int, _NativeResource]] = []
        for binding in bindings:
            resource: _NativeResource | None = self._resources.get((group, binding.binding))
            if resource is None:
                raise RuntimeError(f"셰이더가 사용하는 {binding.description}에 리소스를 바인딩하지 않았습니다.")

            resources.append((binding.binding, resource))

        key: tuple[object, ...] = (layout, *resources)
        native_group: wgpu.GPUBindGroup | None = self._groups.get(key)
        if native_group is None:
            native_group = self._uniforms.pool.create_bind_group(layout, resources)
            self._groups[key] = native_group

        encoder.set_bind_group(group, native_group)
