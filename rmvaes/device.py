"""Accelerator selection and synchronization."""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Detect the best available accelerator.

    Returns:
        device: CUDA, MPS, or CPU device.
    """
    if torch.cuda.is_available():
        print("偵測到 NVIDIA GPU (CUDA)，將使用 CUDA 進行加速。")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        print("偵測到 Apple Silicon (MPS)，將使用 Mac GPU 進行加速。")
        return torch.device("mps")
    print("警告：未偵測到 GPU 加速環境，將退回使用 CPU。")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Wait until queued device kernels finish.

    Args:
        device: Target torch device.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def release_gpu_memory() -> None:
    """Return cached CUDA blocks so the next chunk can allocate them."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
