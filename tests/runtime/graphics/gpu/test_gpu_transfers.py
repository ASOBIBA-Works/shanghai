"""버퍼와 텍스처 데이터가 전송 전후로 일치하는지 실제 GPU 장치로 검증합니다."""

from __future__ import annotations

import os
from collections.abc import Callable

import pytest

from shanghai.graphics.gpu import (
    GPUBuffer,
    GPUBufferLocation,
    GPUBufferUsage,
    GPUCopyPass,
    GPUTexture,
    GPUTextureFormat,
    GPUTextureLocation,
    GPUTextureTransferInfo,
    GPUTextureType,
    GPUTextureUsage,
    GPUTransferBuffer,
    GPUTransferBufferLocation,
)

from ...gpu_helpers import GPUTester


def _copy(gpu: GPUTester, record: Callable[[GPUCopyPass], object]) -> None:
    command = gpu.device.create_gpu_command_buffer()
    with command.begin_copy_pass() as copy_pass:
        record(copy_pass)

    command.submit()


def test_buffer_round_trip_survives_source_release(gpu: GPUTester) -> None:
    """제출 직후 원본을 해제해도 업로드와 버퍼 간 복사가 완료되는지 검증합니다."""
    data: bytes = os.urandom(1 << 20)
    source: GPUTransferBuffer = gpu.upload_buffer(len(data), data)
    first: GPUBuffer = gpu.buffer(bytes(len(data)))
    second: GPUBuffer = gpu.buffer(bytes(len(data)))

    def record(copy_pass: GPUCopyPass) -> None:
        copy_pass.upload_buffer(GPUTransferBufferLocation(source), GPUBufferLocation(first), len(data))
        copy_pass.copy_buffer(GPUBufferLocation(first), GPUBufferLocation(second), len(data))

    _copy(gpu, record)
    source.release(gpu.device)
    assert gpu.read_buffer(second) == data


def test_buffer_offsets_and_unaligned_reads(gpu: GPUTester) -> None:
    """오프셋을 지정한 쓰기·복사와 정렬되지 않은 범위 읽기를 검증합니다."""
    source: GPUTransferBuffer = gpu.upload_buffer(32, bytes(range(32)))
    source.write(gpu.device, b"ABCD", offset=8)
    buffer: GPUBuffer = gpu.buffer(b"\xff" * 32)
    target: GPUTransferBuffer = gpu.download_buffer(32)

    def record(copy_pass: GPUCopyPass) -> None:
        copy_pass.upload_buffer(GPUTransferBufferLocation(source, 4), GPUBufferLocation(buffer, 16), 12)
        copy_pass.download_buffer(GPUBufferLocation(buffer), GPUTransferBufferLocation(target), 32)

    _copy(gpu, record)
    expected: bytes = b"\xff" * 16 + bytes([4, 5, 6, 7]) + b"ABCD" + bytes([12, 13, 14, 15]) + b"\xff" * 4
    for offset in range(32):
        for size in range(1, 33 - offset):
            assert target.read(gpu.device, size, offset=offset) == expected[offset : offset + size]


def test_transfer_buffer_reuse_keeps_submission_order(gpu: GPUTester) -> None:
    """같은 전송 버퍼를 다시 써도 먼저 제출한 복사가 이전 내용을 사용하는지 검증합니다."""
    source: GPUTransferBuffer = gpu.upload_buffer(4)
    buffer: GPUBuffer = gpu.buffer(bytes(8))
    for index, value in enumerate((b"1111", b"2222")):
        source.write(gpu.device, value)
        location: GPUBufferLocation = GPUBufferLocation(buffer, index * 4)
        command = gpu.device.create_gpu_command_buffer()
        with command.begin_copy_pass() as copy_pass:
            copy_pass.upload_buffer(GPUTransferBufferLocation(source), location, 4)

        command.submit()

    assert gpu.read_buffer(buffer) == b"11112222"


def test_whole_buffer_copy_allows_unaligned_size(gpu: GPUTester) -> None:
    """크기가 4의 배수가 아닌 버퍼도 전체를 복사할 수 있는지 검증합니다."""
    assert gpu.read_buffer(gpu.buffer(b"abcdef", GPUBufferUsage.INDEX)) == b"abcdef"


def test_transfer_buffer_rejects_invalid_access(gpu: GPUTester) -> None:
    """정렬·범위·용도에 맞지 않는 전송 버퍼 접근을 거부하는지 검증합니다."""
    upload: GPUTransferBuffer = gpu.upload_buffer(32)
    download: GPUTransferBuffer = gpu.download_buffer(32)
    with pytest.raises(ValueError):
        upload.write(gpu.device, b"abcd", offset=2)
    with pytest.raises(ValueError):
        upload.write(gpu.device, b"abcdef")
    with pytest.raises(ValueError):
        upload.write(gpu.device, bytes(36))
    with pytest.raises(ValueError, match="업로드용"):
        download.write(gpu.device, b"abcd")
    with pytest.raises(ValueError, match="다운로드용"):
        upload.read(gpu.device, 4)

    upload.release(gpu.device)
    upload.release(gpu.device)
    assert not upload.is_valid
    with pytest.raises(RuntimeError, match="해제"):
        upload.write(gpu.device, b"abcd")


def test_buffer_copy_rejects_invalid_arguments(gpu: GPUTester) -> None:
    """잘못된 버퍼 복사 인자와 종료된 패스의 사용을 거부하는지 검증합니다."""
    upload: GPUTransferBuffer = gpu.upload_buffer(16)
    download: GPUTransferBuffer = gpu.download_buffer(16)
    buffer: GPUBuffer = gpu.buffer(bytes(16))
    command = gpu.device.create_gpu_command_buffer()
    with command.begin_copy_pass() as copy_pass:
        with pytest.raises(ValueError, match="4의 배수"):
            copy_pass.upload_buffer(GPUTransferBufferLocation(upload, 2), GPUBufferLocation(buffer), 4)
        with pytest.raises(ValueError, match="업로드용"):
            copy_pass.upload_buffer(GPUTransferBufferLocation(download), GPUBufferLocation(buffer), 16)
        with pytest.raises(ValueError, match="다운로드용"):
            copy_pass.download_buffer(GPUBufferLocation(buffer), GPUTransferBufferLocation(upload), 16)
        with pytest.raises(ValueError, match="같은 GPU 버퍼"):
            copy_pass.copy_buffer(GPUBufferLocation(buffer), GPUBufferLocation(buffer, 8), 4)

    command.cancel()
    with pytest.raises(RuntimeError, match="이미 종료"):
        copy_pass.upload_buffer(GPUTransferBufferLocation(upload), GPUBufferLocation(buffer), 4)


# 너비 64는 행 간격이 256바이트로 정렬되고 나머지는 한 행씩 나누어 복사하는 경로를 거칩니다.
@pytest.mark.parametrize(("width", "height"), [(64, 16), (50, 13), (1, 7), (7, 1)])
def test_texture_round_trip(gpu: GPUTester, width: int, height: int) -> None:
    """행 간격 정렬 여부와 관계없이 텍스처 내용이 보존되는지 검증합니다."""
    data: bytes = os.urandom(width * height * 4)
    location: GPUTextureLocation = GPUTextureLocation(gpu.texture(width, height))
    gpu.upload(location, data, (width, height, 1), offset=20)
    assert gpu.download(location, (width, height, 1), offset=12) == data


def test_texture_partial_region_with_row_padding(gpu: GPUTester) -> None:
    """행 간격이 있는 데이터를 텍스처 일부에만 반영하는지 검증합니다."""
    texture: GPUTexture = gpu.texture(16, 16)
    base: bytes = os.urandom(16 * 16 * 4)
    part: bytes = os.urandom(8 * 3 * 4)
    region: GPUTextureLocation = GPUTextureLocation(texture, x=2, y=4)
    gpu.upload(GPUTextureLocation(texture), base, (16, 16, 1))
    gpu.upload(region, part, (5, 3, 1), pixels_per_row=8)

    rows: list[bytes] = [part[row * 32 : row * 32 + 20] for row in range(3)]
    expected: bytearray = bytearray(base)
    for index, row in enumerate(rows):
        start: int = ((4 + index) * 16 + 2) * 4
        expected[start : start + 20] = row

    assert gpu.download(GPUTextureLocation(texture), (16, 16, 1)) == expected
    assert gpu.download(region, (5, 3, 1), pixels_per_row=64) == b"".join(rows)


def test_texture_array_layers_and_texture_copy(gpu: GPUTester) -> None:
    """배열 레이어별 전송과 텍스처 간 영역 복사를 검증합니다."""
    array: GPUTexture = gpu.texture(10, 10, texture_type=GPUTextureType.TEXTURE_2D_ARRAY, layers=3)
    layers: list[bytes] = [os.urandom(400) for _ in range(3)]
    for index, layer in enumerate(layers):
        gpu.upload(GPUTextureLocation(array, layer=index), layer, (10, 10, 1))

    for index, layer in enumerate(layers):
        assert gpu.download(GPUTextureLocation(array, layer=index), (10, 10, 1)) == layer

    target: GPUTextureLocation = GPUTextureLocation(gpu.texture(16, 16), x=3, y=4)
    _copy(
        gpu, lambda copy_pass: copy_pass.copy_texture(GPUTextureLocation(array, x=1, y=1, layer=2), target, (6, 5, 1))
    )
    expected: bytes = b"".join(layers[2][(row * 10 + 1) * 4 : (row * 10 + 7) * 4] for row in range(1, 6))
    assert gpu.download(target, (6, 5, 1)) == expected


@pytest.mark.parametrize("width", [5, 64])
def test_volume_texture_round_trip(gpu: GPUTester, width: int) -> None:
    """3차원 텍스처의 모든 깊이 단면이 보존되는지 검증합니다."""
    data: bytes = os.urandom(width * 6 * 4 * 4)
    volume: GPUTexture = gpu.texture(width, 6, texture_type=GPUTextureType.TEXTURE_3D, layers=4)
    gpu.upload(GPUTextureLocation(volume), data, (width, 6, 4))
    assert gpu.download(GPUTextureLocation(volume), (width, 6, 4)) == data


def test_mip_level_transfer(gpu: GPUTester) -> None:
    """지정한 밉맵 레벨로 전송하는지 검증합니다."""
    data: bytes = os.urandom(64)
    location: GPUTextureLocation = GPUTextureLocation(gpu.texture(16, 16, levels=3), mip_level=2)
    gpu.upload(location, data, (4, 4, 1))
    assert gpu.download(location, (4, 4, 1)) == data


def test_texture_transfer_rejects_invalid_arguments(gpu: GPUTester) -> None:
    """범위·정렬·형식·용도에 맞지 않는 텍스처 전송을 거부하는지 검증합니다."""
    upload: GPUTransferBuffer = gpu.upload_buffer(64)
    download: GPUTransferBuffer = gpu.download_buffer(64)
    location: GPUTextureLocation = GPUTextureLocation(gpu.texture(16, 16))
    depth: GPUTexture = gpu.texture(4, 4, GPUTextureFormat.D24_UNORM, GPUTextureUsage.DEPTH_STENCIL_TARGET)
    command = gpu.device.create_gpu_command_buffer()
    with command.begin_copy_pass() as copy_pass:
        with pytest.raises(ValueError, match="유효 범위"):
            copy_pass.upload_texture(GPUTextureTransferInfo(upload), location, (16, 16, 1))
        with pytest.raises(ValueError, match="크기를 벗어났습니다"):
            copy_pass.upload_texture(GPUTextureTransferInfo(upload), location, (128, 4, 1))
        with pytest.raises(ValueError, match="행 간격"):
            copy_pass.upload_texture(GPUTextureTransferInfo(upload, pixels_per_row=2), location, (4, 1, 1))
        with pytest.raises(ValueError, match="4의 배수"):
            copy_pass.upload_texture(GPUTextureTransferInfo(upload, offset=2), location, (1, 1, 1))
        with pytest.raises(ValueError, match="텍스처 형식"):
            copy_pass.upload_texture(GPUTextureTransferInfo(upload), GPUTextureLocation(depth), (4, 4, 1))
        with pytest.raises(ValueError, match="업로드용"):
            copy_pass.upload_texture(GPUTextureTransferInfo(download), location, (4, 4, 1))
        with pytest.raises(ValueError, match="다운로드용"):
            copy_pass.download_texture(location, GPUTextureTransferInfo(upload), (4, 4, 1))

    command.cancel()
