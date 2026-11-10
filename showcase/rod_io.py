"""Read ROD raw frames into the RGB tensor the GPU pipeline expects.

Each file is a headerless frame, 2880 by 1856, three bytes per pixel. Those
bytes are one little-endian sample on an RGGB Bayer mosaic. The full scale
follows the frame. The mosaic is demosaiced to RGB, then the channels are
gained so their means match. RM-VAES keeps that RGB order. Ultralytics YOLO
receives the same image only after the existing RGB-to-BGR conversion.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

RAW_WIDTH = 2880
RAW_HEIGHT = 1856
RAW_BYTES = RAW_WIDTH * RAW_HEIGHT * 3
STANDARD_SCALES = (255, 65535, (1 << 24) - 1)
_BITS = {255: 8, 65535: 16, (1 << 24) - 1: 24}


def infer_full_scale(pixels: np.ndarray) -> int:
    """Choose the 8, 16, or 24-bit full scale that fits this frame.

    The 99th percentile is the level that decides. One saturated code can sit
    far above the rest of a night frame, and that code must not switch the
    whole frame to a wider scale.

    Args:
        pixels: Integer samples, one per pixel.

    Returns:
        scale: ``255``, ``65535``, or ``16777215``.
    """
    level = float(np.percentile(pixels, 99))
    for scale in STANDARD_SCALES:
        if level <= scale:
            return scale
    return STANDARD_SCALES[-1]


def bit_depth_for_scale(scale: int) -> int:
    """Return the bit depth that owns a standard full scale.

    Args:
        scale: One value from ``STANDARD_SCALES``.

    Returns:
        bits: 8, 16, or 24.
    """
    return _BITS[scale]


def _read_pixels(path: Path) -> np.ndarray:
    """Read one headerless 24-bit-container frame as integer samples.

    Args:
        path: ``.raw`` file. The byte count must be exactly ``RAW_BYTES``.

    Returns:
        pixels: Array of shape ``(1856, 2880)``, dtype ``uint32``.

    Raises:
        ValueError: The file is not the expected size.
    """
    data = path.read_bytes()
    if len(data) != RAW_BYTES:
        raise ValueError(f"尺寸不符：{path.name}（{len(data)} bytes）")
    raw = np.frombuffer(data, dtype=np.uint8)
    pixels = (
        raw[0::3].astype(np.uint32)
        | (raw[1::3].astype(np.uint32) << 8)
        | (raw[2::3].astype(np.uint32) << 16)
    )
    return pixels.reshape(RAW_HEIGHT, RAW_WIDTH)


def _demosaic_rggb(pixels: np.ndarray, scale: int) -> np.ndarray:
    """Turn one RGGB mosaic into white-balanced RGB in ``[0, 1]``.

    YOLO in this project is trained on three-channel pictures, so a copied
    gray sample is the wrong input. OpenCV's Bayer conversion supplies the
    missing colors. Gray-world gains then keep a night frame from staying
    stuck on one cast. Samples above the chosen scale are clipped.

    Args:
        pixels: Mosaic of shape ``(1856, 2880)``.
        scale: Full scale selected for this frame.

    Returns:
        rgb: Float32 array of shape ``(1856, 2880, 3)``, RGB order.
    """
    mosaic = np.clip(pixels.astype(np.float32) / float(scale), 0.0, 1.0)
    mosaic_u16 = np.rint(mosaic * 65535.0).astype(np.uint16)
    rgb = cv2.cvtColor(mosaic_u16, cv2.COLOR_BAYER_RG2RGB).astype(np.float32) / 65535.0
    means = rgb.mean(axis=(0, 1))
    green = float(means[1])
    gains = green / np.maximum(means, 1e-6)
    return np.clip(rgb * gains.reshape(1, 1, 3), 0.0, 1.0)


def load_rod_frame(path: Path) -> tuple[torch.Tensor, int]:
    """Load one ROD frame and the full scale selected for it.

    Args:
        path: ``.raw`` file.

    Returns:
        hdr: CPU float32 tensor of shape ``(3, 1856, 2880)`` in ``[0, 1]``, RGB.
        scale: Full scale used to normalize the mosaic.
    """
    pixels = _read_pixels(path)
    scale = infer_full_scale(pixels)
    rgb = np.ascontiguousarray(_demosaic_rggb(pixels, scale).transpose(2, 0, 1))
    return torch.from_numpy(rgb), scale


def load_rod_image(path: Path) -> torch.Tensor:
    """Load one ROD raw file as RGB float32 in ``[0, 1]``, CHW layout.

    Args:
        path: ``.raw`` file. The byte count must be exactly ``RAW_BYTES``.

    Returns:
        hdr: CPU tensor of shape ``(3, 1856, 2880)`` in RGB order.

    Raises:
        ValueError: The file is not the expected frame size.
    """
    hdr, _scale = load_rod_frame(path)
    return hdr


def display_rod_image(hdr: torch.Tensor, low: float = 0.01, high: float = 0.99) -> torch.Tensor:
    """Stretch one HDR frame so the night scene is visible.

    This is for the input thumbnail only. Fusion still receives the unstretched
    tensor. The 1st and 99th percentiles set the black and white points, so a
    few headlights do not wash the road out to white.

    Args:
        hdr: Float tensor of shape ``(3, H, W)`` or ``(1, 3, H, W)``.
        low: Lower quantile.
        high: Upper quantile.

    Returns:
        preview: Float tensor of shape ``(3, H, W)`` in ``[0, 1]``.
    """
    gray = hdr[0, 0] if hdr.ndim == 4 else hdr[0]
    flat = gray.detach().flatten()
    lo = torch.quantile(flat, low)
    hi = torch.quantile(flat, high)
    vis = ((gray - lo) / (hi - lo).clamp(min=1e-8)).clamp(0.0, 1.0)
    return vis.unsqueeze(0).repeat(3, 1, 1).contiguous()


def list_rod_files(folder: Path) -> tuple[list[Path], list[str]]:
    """List usable RAW frames and explain files that cannot be read.

    Args:
        folder: Directory of ``.raw`` files.

    Returns:
        paths: Frames whose size matches ``RAW_BYTES``, sorted by name.
        problems: Missing folder, empty folder, or wrong-sized files.
    """
    if not folder.is_dir():
        return [], [f"缺少資料夾：{folder}"]

    paths = sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".raw"
    )
    usable: list[Path] = []
    problems: list[str] = []
    for path in paths:
        size = path.stat().st_size
        if size != RAW_BYTES:
            problems.append(f"尺寸不符：{path.name}（{size} bytes）")
            continue
        usable.append(path)
    if not usable and not problems:
        problems.append(f"資料夾裡沒有 .raw：{folder}")
    return usable, problems
