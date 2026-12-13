"""Read ROD frames and labels (Xu et al., CVPR 2023; the public release).

Each ``.raw`` file is a headerless 2880 x 1856 frame with three bytes per
pixel, one little-endian 24-bit sample on a Bayer mosaic (2026-12-13, #100:
the other byte order has no spatial structure).

What the samples are (measured on the release, 2026-12-13, #101):

- RGGB: red at the top-left of every 2x2 cell. Swapping red and blue turns
  the sky orange; the official preprocessing (RAOD ``preprocess_raw.py``)
  also demosaics as RGGB.
- Linear, black level already subtracted, negatives clipped to 0. The
  histogram near 0 is a noise tail cut at 0 (the count at 0 is several times
  the count at 1); dark night frames have up to ~5% zeros in blue.
- One white level per condition, the same in every frame and in all four
  channels: :data:`WHITE_LEVEL`.
- The IMX490 merges several captures; above a few thousand the codes sit on
  lattices whose step grows with the level (about 17 up to ~16k, ~110 near
  250k, ~4000 above 500k) and differs slightly by channel. The scale is
  continuous across the segments: in flat areas the two greens agree within
  ~1% from 100 to 1.2M.
- No white balance and no colour matrix; the release ships neither.

Labels come in two formats: the official Train set ships LabelMe JSON with
two-point rectangles, the official Valid set ships text lines
``class x1 y1 x2 y2``. Both are in pixels of the full frame.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

RAW_WIDTH = 2880
RAW_HEIGHT = 1856
RAW_BYTES = RAW_WIDTH * RAW_HEIGHT * 3

CLASSES = ("Car", "Pedestrian", "Cyclist", "Truck", "Tram")
"""The five classes of the public release (the paper lists six)."""

CONDITIONS = ("day", "night")

BAYER_PATTERN = "RGGB"
"""Colour of the 2x2 cell read row by row; :func:`pack_bayer` keeps this order."""

WHITE_LEVEL = {"day": 15_965_461, "night": 15_990_553}
"""Saturated sample value by condition (black level is already 0)."""

_STEM = re.compile(r"^(day|night)-(\d{5})$")


def parse_stem(stem: str) -> tuple[str, int]:
    """Split a frame name such as ``night-06010`` into condition and number.

    Args:
        stem: File name without extension.

    Returns:
        condition: ``day`` or ``night``.
        number: Frame number; consecutive numbers are consecutive video samples.

    Raises:
        ValueError: The name does not follow the release's pattern.
    """
    match = _STEM.match(stem)
    if match is None:
        raise ValueError(f"不是 ROD 的檔名：{stem}")
    return match[1], int(match[2])


def frame_stem(condition: str, number: int) -> str:
    """Build the file name stem of one frame.

    Args:
        condition: ``day`` or ``night``.
        number: Frame number.

    Returns:
        stem: For example ``night-06010``.
    """
    return f"{condition}-{number:05d}"


def decode_mosaic(data: bytes, name: str = "frame") -> np.ndarray:
    """Decode the bytes of one frame into 24-bit samples.

    Args:
        data: File content; must be exactly ``RAW_BYTES`` long.
        name: File name used in the error message.

    Returns:
        mosaic: ``uint32`` array of shape ``(1856, 2880)``, values below ``2**24``.

    Raises:
        ValueError: The data is not the expected size.
    """
    if len(data) != RAW_BYTES:
        raise ValueError(f"ROD RAW 大小不符：{name}（{len(data)} bytes，應為 {RAW_BYTES}）")
    raw = np.frombuffer(data, dtype=np.uint8)
    mosaic = raw[0::3].astype(np.uint32) | (raw[1::3].astype(np.uint32) << 8) | (raw[2::3].astype(np.uint32) << 16)
    return mosaic.reshape(RAW_HEIGHT, RAW_WIDTH)


def read_mosaic(path: Path) -> np.ndarray:
    """Read one ``.raw`` file.

    Args:
        path: Frame file.

    Returns:
        mosaic: See :func:`decode_mosaic`.

    Raises:
        ValueError: The file is not the expected size.
    """
    return decode_mosaic(path.read_bytes(), path.name)


def read_boxes(path: Path) -> list[tuple[str, list[float]]]:
    """Read one label file of either format.

    Args:
        path: ``.json`` (official Train) or ``.txt`` (official Valid).

    Returns:
        boxes: ``(class, [x1, y1, x2, y2])`` with ``x1 <= x2`` and ``y1 <= y2``,
        in pixels of the full frame. Empty for a frame without objects.

    Raises:
        ValueError: A shape or line cannot be read, or a class is unknown.
    """
    boxes: list[tuple[str, list[float]]] = []
    if path.suffix == ".json":
        for shape in json.loads(path.read_text(encoding="utf-8"))["shapes"]:
            if shape.get("shape_type") != "rectangle" or len(shape["points"]) != 2:
                raise ValueError(f"{path.name}：不支援的標註形狀 {shape.get('shape_type')}")
            (ax, ay), (bx, by) = shape["points"]
            boxes.append((str(shape["label"]), [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]))
    elif path.suffix == ".txt":
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{path.name} 第 {number} 行格式不符：{line!r}")
            ax, ay, bx, by = (float(v) for v in parts[1:])
            boxes.append((parts[0], [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]))
    else:
        raise ValueError(f"不支援的標註格式：{path.name}")
    unknown = {name for name, _ in boxes} - set(CLASSES)
    if unknown:
        raise ValueError(f"{path.name}：未知的類別 {sorted(unknown)}")
    return boxes


def pack_bayer(mosaic: np.ndarray, condition: str) -> np.ndarray:
    """Split a mosaic into its four colour planes, scaled so saturation is 1.

    Args:
        mosaic: Output of :func:`decode_mosaic`, shape ``(1856, 2880)``.
        condition: ``day`` or ``night``; selects the white level.

    Returns:
        planes: ``float32`` array of shape ``(4, 928, 1440)`` in the order
        R, G (red rows), G (blue rows), B; linear, ``[0, 1]``.

    Raises:
        ValueError: The mosaic shape or the condition is wrong.
    """
    if mosaic.shape != (RAW_HEIGHT, RAW_WIDTH):
        raise ValueError(f"ROD 馬賽克的形狀應為 {(RAW_HEIGHT, RAW_WIDTH)}，收到 {mosaic.shape}")
    if condition not in WHITE_LEVEL:
        raise ValueError(f"未知的拍攝條件：{condition}")
    planes = np.stack([mosaic[0::2, 0::2], mosaic[0::2, 1::2], mosaic[1::2, 0::2], mosaic[1::2, 1::2]])
    return (planes.astype(np.float64) / WHITE_LEVEL[condition]).astype(np.float32)


def half_rgb(planes: np.ndarray) -> np.ndarray:
    """Camera RGB at half resolution, one pixel per Bayer cell.

    No interpolation, white balance, or colour matrix: red and blue are taken
    as they are and the two greens are averaged.

    Args:
        planes: Output of :func:`pack_bayer`, shape ``(4, H, W)``.

    Returns:
        rgb: ``float32`` array of shape ``(3, H, W)``, linear camera RGB.
    """
    return np.stack([planes[0], (planes[1] + planes[2]) / 2, planes[3]]).astype(np.float32)


def read_planes(path: Path) -> np.ndarray:
    """Read one frame as four scaled colour planes.

    Args:
        path: Frame file named like ``night-06010.raw``.

    Returns:
        planes: See :func:`pack_bayer`.

    Raises:
        ValueError: The name, size, or shape is wrong.
    """
    condition, _ = parse_stem(path.stem)
    return pack_bayer(read_mosaic(path), condition)
