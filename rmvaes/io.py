"""Image loading, device transfer, and writing for the pipeline."""

from __future__ import annotations

import glob
import os

import cv2
import kornia as K
import numpy as np
import torch
from kornia.io import ImageLoadType
from tqdm import tqdm

from rmvaes.config import CHUNK_SIZE
from rmvaes.device import synchronize


def get_image_paths(folder_path: str, extension: str = "*.png") -> list[str]:
    """List image paths in a folder.

    Args:
        folder_path: Directory that contains input images.
        extension: Glob pattern for file names. Default ``*.png``.

    Returns:
        image_paths: Absolute paths, empty if the folder is missing.
    """
    if not os.path.exists(folder_path):
        print(f"錯誤：找不到資料夾 '{folder_path}'。")
        return []
    search_pattern = os.path.join(folder_path, extension)
    return [os.path.abspath(path) for path in glob.glob(search_pattern)]


def load_hdr_image(path: str) -> torch.Tensor | None:
    """Load one HDR image to CPU as RGB float32 in [0, 1], CHW layout.

    Args:
        path: Image file path.

    Returns:
        hdr: CPU tensor of shape (3, H, W), or ``None`` if loading fails.
    """
    try:
        img = K.io.load_image(path, ImageLoadType.UNCHANGED, device="cpu")
    except Exception as exc:
        print(f"無法讀取影像: {path} ({exc})")
        return None

    if img.shape[0] == 4:
        img = img[:3]

    if img.dtype == torch.uint16:
        hdr = img.float() / 65535.0
    elif img.dtype == torch.uint8:
        hdr = img.float() / 255.0
    elif img.dtype.is_floating_point:
        hdr = img.float()
    else:
        print(f"不支援的影像型態 {img.dtype}: {path}")
        return None

    return hdr.contiguous()


def load_all_hdr_images(image_paths: list[str]) -> tuple[list[torch.Tensor], list[str]]:
    """Read every image from disk into CPU memory.

    Args:
        image_paths: Paths to load.

    Returns:
        cpu_images: CPU float32 CHW tensors in [0, 1].
        valid_paths: Paths that loaded successfully, aligned with ``cpu_images``.
    """
    cpu_images: list[torch.Tensor] = []
    valid_paths: list[str] = []
    for path in tqdm(image_paths, desc="載入影像"):
        hdr = load_hdr_image(path)
        if hdr is None:
            continue
        if hdr.device.type == "cpu" and torch.cuda.is_available():
            hdr = hdr.pin_memory()
        cpu_images.append(hdr)
        valid_paths.append(path)
    return cpu_images, valid_paths


def upload_to_gpu(cpu_images: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    """Upload a preloaded CPU batch to the compute device.

    Args:
        cpu_images: CPU tensors from :func:`load_all_hdr_images`.
        device: Destination device.

    Returns:
        gpu_images: The same tensors on ``device``.
    """
    gpu_images = [
        img.to(device, non_blocking=True) for img in tqdm(cpu_images, desc="上傳至 GPU")
    ]
    synchronize(device)
    return gpu_images


def stack_same_size(gpu_images: list[torch.Tensor]) -> torch.Tensor | None:
    """Stack GPU images when they share one CHW shape.

    Args:
        gpu_images: Per-image GPU tensors of shape (C, H, W).

    Returns:
        batch: Tensor of shape (N, C, H, W), or ``None`` if shapes differ.
    """
    shapes = {tuple(img.shape) for img in gpu_images}
    if len(shapes) != 1:
        return None
    return torch.stack(gpu_images, dim=0)


def iter_chunks(items: list, size: int = CHUNK_SIZE) -> list[list]:
    """Split a sequence into consecutive chunks.

    Args:
        items: Sequence to split.
        size: Maximum number of items in one chunk. Default 32.

    Returns:
        chunks: Lists of at most ``size`` items, in the original order.
    """
    return [items[start:start + size] for start in range(0, len(items), size)]


def save_ldr_images(
    gpu_ldr_images: list[torch.Tensor],
    valid_paths: list[str],
    output_folder: str,
) -> None:
    """Download fused LDR images once, then write them with OpenCV on CPU.

    Args:
        gpu_ldr_images: GPU RGB tensors of shape (3, H, W), float32 in [0, 1].
        valid_paths: Original paths, same order as ``gpu_ldr_images``.
        output_folder: Directory for PNG outputs.
    """
    os.makedirs(output_folder, exist_ok=True)

    batch = stack_same_size(gpu_ldr_images)
    if batch is not None:
        ldr_u8 = batch.clamp(0.0, 1.0).mul(255.0).to(torch.uint8)
        ldr_bgr = ldr_u8[:, [2, 1, 0]].permute(0, 2, 3, 1).contiguous().cpu().numpy()
        for i, src_path in enumerate(tqdm(valid_paths, desc="寫入影像")):
            save_path = os.path.join(output_folder, os.path.basename(src_path))
            cv2.imwrite(save_path, ldr_bgr[i])
        return

    for gpu_img, src_path in tqdm(
        list(zip(gpu_ldr_images, valid_paths)),
        desc="寫入影像",
    ):
        ldr_u8 = gpu_img.clamp(0.0, 1.0).mul(255.0).to(torch.uint8)
        ldr_bgr = ldr_u8[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()
        save_path = os.path.join(output_folder, os.path.basename(src_path))
        cv2.imwrite(save_path, ldr_bgr)


def tensor_to_bgr(image: torch.Tensor) -> np.ndarray:
    """Convert one RGB or single-channel tensor in ``[0, 1]`` to rounded uint8 BGR.

    Args:
        image: Tensor of shape ``(3, H, W)`` or ``(1, H, W)``.

    Returns:
        bgr: uint8 BGR array of shape ``(H, W, 3)``.
    """
    if image.shape[0] == 1:
        gray = image[0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rgb_u8 = image.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    return rgb_u8[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()


def mask_to_bgr(mask: torch.Tensor) -> np.ndarray:
    """Turn the boolean dark mask into a viewable image.

    ``1`` is low light and becomes 255. ``0`` is bright and stays 0.

    Args:
        mask: Mask of shape ``(1, H, W)``.

    Returns:
        bgr: uint8 BGR image of shape ``(H, W, 3)``.
    """
    gray = (mask[0] >= 0.5).to(torch.uint8).mul(255).cpu().numpy()
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
