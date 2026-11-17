"""Box painting and the small JPEG views the showcase pages download."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from showcase.common.detection import map_class_name

CLASS_COLORS = {
    "bicycle": (31, 119, 180),
    "bottle": (255, 127, 14),
    "bus": (44, 160, 44),
    "car": (214, 39, 40),
    "chair": (148, 103, 189),
    "dining table": (140, 86, 75),
    "diningtable": (140, 86, 75),
    "motorcycle": (227, 119, 194),
    "motorbike": (227, 119, 194),
    "tv": (23, 190, 207),
    "tvmonitor": (23, 190, 207),
}
FALLBACK_COLOR = (120, 120, 120)
FONT = cv2.FONT_HERSHEY_SIMPLEX
JPEG_QUALITY = 90


def class_color(name: str) -> tuple[int, int, int]:
    """Return the RGB color assigned to a class name.

    Args:
        name: Class name from a label or a detector.

    Returns:
        color: RGB tuple. Unknown classes use a neutral gray.
    """
    mapped = map_class_name(name)
    return CLASS_COLORS.get(mapped, CLASS_COLORS.get(name, FALLBACK_COLOR))


def to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV image to RGB uint8.

    Args:
        image: Array from ``cv2.imread``, any depth or channel count.

    Returns:
        rgb: RGB uint8 array of shape (H, W, 3).
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.dtype == np.uint16:
        image = (image.astype(np.uint32) * 255 // 65535).astype(np.uint8)
    elif np.issubdtype(image.dtype, np.floating):
        scaled = image * 255.0 if float(np.nanmax(image)) <= 1.0 else image
        image = np.clip(np.nan_to_num(scaled), 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    channels = image.shape[-1]
    if channels == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif channels == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image)


def to_pixels(box: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Convert a normalized box into pixel coordinates for one image.

    Args:
        box: Box dict. ``xyxy`` is 0–1 when ``normalized`` is true.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        pixel_box: Copy whose ``xyxy`` is in pixels.
    """
    xyxy = [float(value) for value in box["xyxy"]]
    if box.get("normalized"):
        x1, y1, x2, y2 = xyxy
        xyxy = [x1 * width, y1 * height, x2 * width, y2 * height]
    return {**box, "xyxy": xyxy, "normalized": False}


def paint_box(
    image: np.ndarray,
    xyxy: list[float],
    label: str,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Paint one labeled rectangle onto an RGB image.

    Args:
        image: RGB uint8 image, modified in place.
        xyxy: ``[x1, y1, x2, y2]`` in pixels.
        label: Text drawn above the rectangle.
        color: RGB color.
        thickness: Rectangle stroke width.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(float(value))) for value in xyxy)
    x1 = min(max(x1, 0), width - 1)
    x2 = min(max(x2, 0), width - 1)
    y1 = min(max(y1, 0), height - 1)
    y2 = min(max(y2, 0), height - 1)
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    cv2.rectangle(image, (left, top), (right, bottom), color, thickness)

    scale = max(0.5, thickness / 3)
    (text_width, text_height), baseline = cv2.getTextSize(label, FONT, scale, thickness)
    label_top = max(0, top - text_height - baseline - 4)
    cv2.rectangle(
        image,
        (left, label_top),
        (min(width - 1, left + text_width + 6), min(height - 1, label_top + text_height + baseline + 4)),
        color,
        -1,
    )
    cv2.putText(
        image,
        label,
        (left + 3, label_top + text_height + 1),
        FONT,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def write_view(
    source: Path,
    predictions: list[dict[str, Any]],
    dest: Path,
    *,
    height: int | None = None,
    width: int | None = None,
    thickness: int | None = None,
    map_names: bool = True,
) -> None:
    """Resize one image to a fixed height or width and burn in its boxes as a JPEG.

    The page downloads this view instead of the full frame on every click.

    Args:
        source: Full-size image. 16-bit files are scaled to 8 bits.
        predictions: Boxes in ``source`` coordinates. Empty draws no boxes.
        dest: JPEG path to write.
        height: Target height. Give exactly one of ``height`` and ``width``.
        width: Target width.
        thickness: Box stroke. Default scales with the view height.
        map_names: Rename COCO classes onto the LOD label set in the box labels.

    Raises:
        ValueError: The source cannot be read, or the size arguments are wrong.
    """
    if (height is None) == (width is None):
        raise ValueError("write_view 需要 height 或 width 其中一個。")
    loaded = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if loaded is None:
        raise ValueError(f"無法讀取：{source}")
    rgb = to_rgb_uint8(loaded)
    source_height, source_width = rgb.shape[:2]
    if height is not None:
        view_height = height
        view_width = max(1, int(round(source_width * (height / source_height))))
    else:
        view_width = int(width)
        view_height = max(1, int(round(source_height * (view_width / source_width))))
    view = cv2.resize(rgb, (view_width, view_height), interpolation=cv2.INTER_AREA)
    scale_x = view_width / source_width
    scale_y = view_height / source_height
    stroke = thickness if thickness is not None else max(2, int(round(view_height / 420 * 2)))
    for box in predictions:
        pixels = to_pixels(box, source_width, source_height)
        x1, y1, x2, y2 = (float(value) for value in pixels["xyxy"])
        name = map_class_name(str(box["cls"])) if map_names else str(box["cls"])
        paint_box(
            view,
            [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
            f"{name} {float(box['conf']):.2f}",
            class_color(name),
            stroke,
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(dest),
        cv2.cvtColor(view, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
    )


ViewSpec = tuple[str, str | None, str, str]
"""``(image key, prediction key or None, output key, file suffix)``."""


def write_views(
    record: dict[str, Any],
    manifest_dir: Path,
    specs: tuple[ViewSpec, ...],
    **view_args: Any,
) -> dict[str, str]:
    """Write every page JPEG listed in ``specs`` for one manifest record.

    Args:
        record: Manifest record with full-size image paths and predictions.
        manifest_dir: Directory that owns ``images`` and the manifest.
        specs: Which source image, boxes, and output key each view uses.
        **view_args: Forwarded to :func:`write_view`.

    Returns:
        names: Output keys to paths relative to ``manifest_dir``. A view is
        omitted when its source image is missing.
    """
    written: dict[str, str] = {}
    image_dir = manifest_dir / "images"
    for image_key, pred_key, out_key, suffix in specs:
        relative = record.get(image_key)
        if not relative:
            continue
        source = manifest_dir / str(relative)
        if not source.is_file():
            continue
        dest = image_dir / f"{record['id']}{suffix}"
        boxes = list(record.get(pred_key) or []) if pred_key else []
        write_view(source, boxes, dest, **view_args)
        written[out_key] = dest.relative_to(manifest_dir).as_posix()
    return written
