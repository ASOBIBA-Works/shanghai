"""GPU 명령 제출 완료 여부를 확인하고 대기하는 펜스를 정의합니다."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from .gpu_resource import GPUResource

if TYPE_CHECKING:
    import wgpu

    from .gpu_device import GPUDevice


class GPUFence(GPUResource):
    """명령 버퍼 제출의 완료 확인과 대기 기능을 제공합니다."""

    def __init__(self, handle: wgpu.GPUPromise[None]) -> None:
        """제출 직후 얻은 완료 알림을 감싸 초기화합니다.

        Args:
            handle: 제출한 작업이 끝나면 완료되는 wgpu 프로미스
        """
        self._handle: wgpu.GPUPromise[None] | None = handle

    def is_completed(self, device: GPUDevice) -> bool:
        """연결된 GPU 명령 제출이 완료되었는지 반환합니다.

        Args:
            device: 해당 펜스를 생성한 GPU 장치

        Returns:
            제출된 명령이 완료되었으면 True, 아니면 False

        Raises:
            RuntimeError: 펜스 또는 장치가 이미 해제된 경우
        """
        self._require_device(device)
        # wgpu 프로미스에는 기다리지 않고 완료 여부만 조회하는 공개 API가 없습니다.
        return self._native_promise._state != "pending"

    @property
    @override
    def is_valid(self) -> bool:
        """펜스가 아직 해제되지 않았는지 반환합니다."""
        return self._handle is not None

    def wait(self, device: GPUDevice) -> None:
        """연결된 GPU 명령 제출이 끝날 때까지 대기합니다.

        Args:
            device: 해당 펜스를 생성한 GPU 장치

        Raises:
            RuntimeError: 펜스 또는 장치가 이미 해제되었거나 대기에 실패한 경우
        """
        self._require_device(device)
        self._native_promise.sync_wait()

    @override
    def release(self, device: GPUDevice) -> None:
        """완료 알림에 대한 참조를 해제합니다.

        Args:
            device: 해당 펜스를 생성한 GPU 장치

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
        """
        self._handle = None

    @property
    def _native_promise(self) -> wgpu.GPUPromise[None]:
        if self._handle is None:
            raise RuntimeError("GPU 펜스가 이미 해제되었습니다.")

        return self._handle

    @staticmethod
    def _require_device(device: GPUDevice) -> None:
        if not device.is_valid:
            raise RuntimeError("GPU 장치가 이미 종료되었습니다.")
