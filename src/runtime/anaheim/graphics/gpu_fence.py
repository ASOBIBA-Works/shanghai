"""GPU 명령 제출 완료 여부를 확인하고 대기하는 펜스를 정의합니다."""

from __future__ import annotations

from ctypes import byref
from typing import TYPE_CHECKING, override

from .._dependencies import SDL
from ..platform.display import _check_sdl_result
from .gpu_resource import GPUResource

if TYPE_CHECKING:
    from .gpu_device import GPUDevice


class GPUFence(GPUResource):
    """명령 버퍼 제출에 연결된 SDL3 GPU 펜스의 대기와 해제를 제공합니다."""

    def __init__(self, device: GPUDevice, handle: SDL.GPUFence) -> None:
        """제출에서 획득한 네이티브 펜스 핸들을 감싸 초기화합니다.

        Args:
            device: 해당 펜스를 소유하는 GPU 장치
            handle: SDL3 GPU 펜스 네이티브 핸들
        """
        super().__init__(device)
        self._handle: SDL.GPUFence | None = handle

    @property
    def is_completed(self) -> bool:
        """연결된 GPU 명령 제출이 완료되었는지 반환합니다.

        Raises:
            RuntimeError: 펜스 또는 장치가 이미 해제된 경우
        """
        return SDL.QueryGPUFence(self._device._require_open(), self._require_open())

    @property
    @override
    def is_valid(self) -> bool:
        """네이티브 GPU 펜스 핸들이 아직 유효한지 반환합니다."""
        return self._handle is not None

    def wait(self) -> None:
        """연결된 GPU 명령 제출이 끝날 때까지 대기합니다.

        Raises:
            RuntimeError: 펜스가 이미 해제되었거나 대기에 실패한 경우
        """
        handle: SDL.GPUFence = self._require_open()
        success: bool = SDL.WaitForGPUFences(self._device._require_open(), True, byref(handle), 1)
        _check_sdl_result(success, "GPU 펜스 대기")

    @override
    def close(self) -> None:
        """네이티브 GPU 펜스 핸들을 해제합니다.

        Note:
            이미 해제된 상태에서 다시 호출해도 아무 작업도 수행하지 않습니다.
        """
        handle: SDL.GPUFence | None = self._handle
        if handle is None:
            return

        SDL.ReleaseGPUFence(self._device._require_open(), handle)
        self._handle = None

    def _require_open(self) -> SDL.GPUFence:
        if self._handle is None:
            raise RuntimeError("GPU 펜스가 이미 해제되었습니다.")

        return self._handle
