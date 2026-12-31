"""GPU 장치와 리소스의 생성, 옵션 검증, 해제를 실제 GPU 장치로 검증합니다."""

from __future__ import annotations

import pytest

from shanghai.graphics import (
    GPUBuffer,
    GPUBufferOptions,
    GPUBufferUsage,
    GPUDevice,
    GPUDeviceOptions,
    GPUIndexElementSize,
    GPUMesh,
    GPUSampler,
    GPUTarget,
    GPUTexture,
    GPUTextureFormat,
    GPUTextureType,
    GPUTextureUsage,
    GPUTransferBufferOptions,
    GPUTransferBufferUsage,
    RenderSubsystem,
)
from shanghai.graphics import gpu_device as gpu_device_module

from .gpu_helpers import GPUTester


def test_device_properties_and_idempotent_release(gpu_backend: str) -> None:
    """장치 정보 조회, 중복 해제와 해제 이후 사용 거부를 검증합니다."""
    device: GPUDevice = RenderSubsystem()._create_device(GPUDeviceOptions(driver_name=gpu_backend))
    assert device.is_valid
    assert device.driver_name == gpu_backend
    assert device.adapter_name

    fence = device.create_gpu_command_buffer().submit_and_acquire_fence()
    device.wait_for_idle()
    device.release()
    device.release()
    assert not device.is_valid
    with pytest.raises(RuntimeError, match="이미 종료"):
        device.create_gpu_buffer(GPUBufferOptions(GPUBufferUsage.VERTEX, 4))
    with pytest.raises(RuntimeError, match="이미 종료"):
        fence.is_completed(device)


def test_unknown_backend_is_rejected() -> None:
    """사용할 수 없는 백엔드를 지정하면 원인을 알리는지 검증합니다."""
    with pytest.raises(RuntimeError, match="조건에 맞는 어댑터가 없습니다"):
        RenderSubsystem()._create_device(GPUDeviceOptions(driver_name="missing"))


@pytest.mark.parametrize(
    ("texture_format", "usage", "texture_type", "expected"),
    [
        (
            GPUTextureFormat.R8G8B8A8_UNORM,
            GPUTextureUsage.SAMPLER | GPUTextureUsage.COLOR_TARGET,
            GPUTextureType.TEXTURE_2D,
            True,
        ),
        (GPUTextureFormat.D32_FLOAT, GPUTextureUsage.DEPTH_STENCIL_TARGET, GPUTextureType.TEXTURE_2D, True),
        (GPUTextureFormat.R8G8B8A8_UNORM, GPUTextureUsage.SAMPLER, GPUTextureType.CUBE, True),
        (GPUTextureFormat.D32_FLOAT, GPUTextureUsage.COLOR_TARGET, GPUTextureType.TEXTURE_2D, False),
        (GPUTextureFormat.R8G8B8A8_UNORM, GPUTextureUsage.DEPTH_STENCIL_TARGET, GPUTextureType.TEXTURE_2D, False),
        (GPUTextureFormat.INVALID, GPUTextureUsage.SAMPLER, GPUTextureType.TEXTURE_2D, False),
        (
            GPUTextureFormat.R8G8B8A8_UNORM_SRGB,
            GPUTextureUsage.COMPUTE_STORAGE_WRITE,
            GPUTextureType.TEXTURE_2D,
            False,
        ),
        (GPUTextureFormat.D32_FLOAT, GPUTextureUsage.SAMPLER, GPUTextureType.TEXTURE_3D, False),
    ],
)
def test_supports_texture_format(
    gpu_device: GPUDevice,
    texture_format: GPUTextureFormat,
    usage: GPUTextureUsage,
    texture_type: GPUTextureType,
    expected: bool,
) -> None:
    """형식·용도·차원 조합의 지원 여부를 검증합니다."""
    assert gpu_device.supports_texture_format(texture_format, usage, texture_type) is expected


def test_buffer_validation_and_idempotent_release(gpu_device: GPUDevice) -> None:
    """버퍼 크기 검증과 중복 해제를 검증합니다."""
    with pytest.raises(ValueError, match="양수"):
        gpu_device.create_gpu_buffer(GPUBufferOptions(GPUBufferUsage.VERTEX, 0))
    with pytest.raises(ValueError, match="양수"):
        gpu_device.create_gpu_transfer_buffer(GPUTransferBufferOptions(GPUTransferBufferUsage.UPLOAD, 0))

    buffer: GPUBuffer = gpu_device.create_gpu_buffer(GPUBufferOptions(GPUBufferUsage.VERTEX, 16))
    assert buffer.is_valid
    buffer.release(gpu_device)
    buffer.release(gpu_device)
    assert not buffer.is_valid


@pytest.mark.parametrize(
    ("texture_type", "layers", "message"),
    [
        (GPUTextureType.TEXTURE_2D, 2, "1이어야"),
        (GPUTextureType.CUBE, 4, "layer_count_or_depth는 6이어야"),
        (GPUTextureType.CUBE_ARRAY, 8, "6의 배수"),
    ],
)
def test_texture_layer_count_is_validated(
    gpu: GPUTester, texture_type: GPUTextureType, layers: int, message: str
) -> None:
    """텍스처 유형에 맞지 않는 레이어 수를 거부하는지 검증합니다."""
    with pytest.raises(ValueError, match=message):
        gpu.texture(16, 16, texture_type=texture_type, layers=layers)


def test_texture_target_and_sampler_lifetime(gpu: GPUTester) -> None:
    """텍스처 크기 정보, 타깃 변환과 해제 상태를 검증합니다."""
    volume: GPUTexture = gpu.texture(8, 8, texture_type=GPUTextureType.TEXTURE_3D, layers=4)
    assert (volume.depth, volume.layer_count) == (4, 1)

    texture: GPUTexture = gpu.texture(64, 32, usage=GPUTextureUsage.COLOR_TARGET)
    target: GPUTarget = GPUTarget.from_texture(texture)
    assert target.size == (64, 32)
    assert target.texture_format is GPUTextureFormat.R8G8B8A8_UNORM
    texture.release(gpu.device)
    assert not texture.is_valid
    with pytest.raises(RuntimeError, match="해제"):
        GPUTarget.from_texture(texture)

    sampler: GPUSampler = gpu.device.create_gpu_sampler()
    assert sampler.is_valid
    sampler.release(gpu.device)
    assert not sampler.is_valid


def test_mesh_uploads_vertices_and_indices(gpu: GPUTester) -> None:
    """메시의 개수 계산, 업로드 내용과 해제를 검증합니다."""
    vertices: bytes = bytes(range(36))
    indices: bytes = bytes([0, 0, 1, 0, 2, 0])
    mesh: GPUMesh = gpu.device.create_gpu_mesh(vertices, 12, indices, GPUIndexElementSize.UINT16)
    assert (mesh.vertex_count, mesh.index_count) == (3, 3)
    assert gpu.read_buffer(mesh.vertex_buffer) == vertices
    assert gpu.read_buffer(mesh.index_buffer) == indices

    mesh.release(gpu.device)
    assert not mesh.is_valid


def test_mesh_releases_buffers_when_upload_fails(gpu_device: GPUDevice, monkeypatch: pytest.MonkeyPatch) -> None:
    """인덱스 업로드가 실패하면 이미 만든 버퍼를 모두 해제하는지 검증합니다."""
    created: list[GPUBuffer] = []
    create_buffer = GPUDevice.create_gpu_buffer
    write_buffer = gpu_device_module._write_native_buffer

    def track_buffer(device: GPUDevice, options: GPUBufferOptions) -> GPUBuffer:
        created.append(create_buffer(device, options))
        return created[-1]

    def fail_on_index(*args: object) -> None:
        if len(created) == 2 and args[1] is created[1]._native_buffer:
            raise RuntimeError("업로드 실패")

        write_buffer(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(GPUDevice, "create_gpu_buffer", track_buffer)
    monkeypatch.setattr(gpu_device_module, "_write_native_buffer", fail_on_index)
    with pytest.raises(RuntimeError, match="업로드 실패"):
        gpu_device.create_gpu_mesh(bytes(24), 12, bytes(12))

    assert [buffer.is_valid for buffer in created] == [False, False]
