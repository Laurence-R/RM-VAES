"""Read ROD raw frames into the RGB tensor the GPU pipeline expects.

Each file is a headerless frame, 2880 by 1856, three bytes per pixel. Those
bytes are one little-endian sample on an RGGB Bayer mosaic. The full scale
follows the frame. The mosaic is demosaiced to RGB, then the channels are
gained so their means match. RM-VAES keeps that RGB order. Ultralytics YOLO
receives the same image only after the existing RGB-to-BGR conversion.

Experiments use :func:`read_mosaic`, :func:`white_levels`, and
:func:`linear_rgb`, which take an explicit white level. :func:`load_rod_frame`
and :func:`infer_full_scale` pick 8, 16, or 24-bit full scale per frame; that
choice can leave a dark frame too dim for CLAHE, so they are kept only for the
regression check and older scripts.
"""

from __future__ import annotations

import json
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
    return decode_mosaic(path.read_bytes(), path.name)


def decode_mosaic(data: bytes, name: str = "frame") -> np.ndarray:
    """Decode the bytes of one headerless frame.

    Args:
        data: File content; must be exactly ``RAW_BYTES`` long.
        name: File name used in the error message.

    Returns:
        pixels: Array of shape ``(1856, 2880)``, dtype ``uint32``.

    Raises:
        ValueError: The data is not the expected size.
    """
    if len(data) != RAW_BYTES:
        raise ValueError(f"尺寸不符：{name}（{len(data)} bytes）")
    raw = np.frombuffer(data, dtype=np.uint8)
    pixels = (
        raw[0::3].astype(np.uint32)
        | (raw[1::3].astype(np.uint32) << 8)
        | (raw[2::3].astype(np.uint32) << 16)
    )
    return pixels.reshape(RAW_HEIGHT, RAW_WIDTH)


def _demosaic_rggb(pixels: np.ndarray, scale: float) -> np.ndarray:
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


def read_mosaic(path: Path) -> np.ndarray:
    """Read one ROD frame as its raw Bayer mosaic.

    Args:
        path: ``.raw`` file of exactly ``RAW_BYTES`` bytes.

    Returns:
        mosaic: ``uint32`` array of shape ``(1856, 2880)``, RGGB.

    Raises:
        ValueError: The file is not the expected size.
    """
    return _read_pixels(path)


def white_levels(mosaic: np.ndarray, percentiles: list[float]) -> list[float]:
    """Pick the mosaic value that becomes full white, once per percentile.

    This is the white-point (automatic exposure) step used in the experiments:
    values above the level are clipped. ``100`` means the frame maximum.

    Args:
        mosaic: Bayer mosaic from :func:`read_mosaic`.
        percentiles: Percentiles in ``[0, 100]``.

    Returns:
        levels: One level per percentile, at least 1.
    """
    values = np.percentile(mosaic, percentiles)
    return [max(float(value), 1.0) for value in np.atleast_1d(values)]


def linear_rgb(mosaic: np.ndarray, white: float) -> np.ndarray:
    """Normalize, demosaic, and white-balance one mosaic; no tone curve.

    Steps 2 to 4 of the simplified ISP (see :mod:`rmvaes.baselines.isp`): divide
    by ``white`` and clip to ``[0, 1]``, quantize to 16 bits, bilinear RGGB
    demosaic (OpenCV), then gray-world gains. The result is the HDR input of the
    RM-VAES methods and the input of the Baseline's gamma curve.

    Args:
        mosaic: Bayer mosaic from :func:`read_mosaic`.
        white: Level from :func:`white_levels`.

    Returns:
        rgb: Float32 array of shape ``(1856, 2880, 3)`` in ``[0, 1]``, RGB order.
    """
    return _demosaic_rggb(mosaic, white)


def read_boxes(path: Path) -> list[tuple[str, list[float]]]:
    """Read one ROD annotation file.

    Train annotations are LabelMe JSON with two-point rectangles; Valid
    annotations are text lines ``class x1 y1 x2 y2``. Both are in pixels of the
    2880 x 1856 frame.

    Args:
        path: ``.json`` or ``.txt`` annotation.

    Returns:
        boxes: ``(class, [x1, y1, x2, y2])`` with ``x1 <= x2`` and ``y1 <= y2``.

    Raises:
        ValueError: A line or shape cannot be read.
    """
    boxes: list[tuple[str, list[float]]] = []
    if path.suffix == ".json":
        for shape in json.loads(path.read_text(encoding="utf-8"))["shapes"]:
            if shape.get("shape_type") != "rectangle" or len(shape["points"]) != 2:
                raise ValueError(f"{path.name}：不支援的標註形狀 {shape.get('shape_type')}")
            (ax, ay), (bx, by) = shape["points"]
            boxes.append((str(shape["label"]), [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]))
        return boxes
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path.name} 第 {number} 行格式不符：{line!r}")
        ax, ay, bx, by = (float(v) for v in parts[1:])
        boxes.append((parts[0], [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]))
    return boxes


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
