"""Ego-vehicle masks for ROD.

ROD's camera is mounted on the side of the car, so part of the ego vehicle's
body shows at the left or right edge of the frame. A COCO detector often calls
it a car. Experiment A scores ROD twice: with the body as an ignore region (the
main result) and without (a sensitivity analysis).

There are three mounts. Each template is the region that is ego body in more
than half of the tuning runs of that mount, traced on the mean edge map of the
run's 20 frames. Templates use tuning frames only.

Which mount a frame uses was read from the images, never from labels: the
tuning runs one by one, and for the test frames (official Valid) a sweep every
25 frames refined to the single switch at day frame 1545. Every night frame
inspected (all tuning runs and every 50th test frame) uses the right mount.
"""

from __future__ import annotations

import cv2
import numpy as np

from rmvaes.datasets.rod import RAW_HEIGHT, RAW_WIDTH

EGO_TEMPLATES: dict[str, tuple[tuple[float, float], ...]] = {
    "night-right": (
        (1.0, 0.38), (0.99, 0.40), (0.95, 0.45), (0.90, 0.50), (0.82, 0.60),
        (0.73, 0.70), (0.68, 0.80), (0.66, 0.90), (0.66, 1.0), (1.0, 1.0),
    ),
    "day-right": ((1.0, 0.03), (0.99, 0.05), (0.88, 0.55), (0.86, 0.60), (0.85, 0.70), (0.85, 1.0), (1.0, 1.0)),
    "day-left": ((0.0, 0.20), (0.05, 0.30), (0.08, 0.50), (0.09, 0.70), (0.09, 1.0), (0.0, 1.0)),
}
"""Polygons in fractions of the image, ``(x / width, y / height)``."""

EGO_MOUNTS: tuple[tuple[str, int, int, str], ...] = (
    ("night", 0, 99_999, "night-right"),
    # Tuning runs (official Train).
    ("day", 2420, 2439, "day-left"),
    ("day", 2736, 2755, "day-left"),
    ("day", 3084, 3103, "day-left"),
    ("day", 3389, 3408, "day-right"),
    ("day", 3798, 3817, "day-right"),
    ("day", 4093, 4112, "day-right"),
    ("day", 4501, 4520, "day-right"),
    ("day", 4874, 4893, "day-left"),
    ("day", 5328, 5347, "day-left"),
    ("day", 5963, 5982, "day-left"),
    # Test (official Valid).
    ("day", 0, 1544, "day-right"),
    ("day", 1545, 1999, "day-left"),
)
"""``(condition, first id, last id, template)``; ids are inclusive."""


def ego_template(frame_id: str) -> str:
    """Template of one frame.

    Args:
        frame_id: ROD frame id such as ``day-01545``.

    Returns:
        name: Key of :data:`EGO_TEMPLATES`.

    Raises:
        ValueError: The id is malformed or no mount was recorded for it.
    """
    condition, _, number = frame_id.partition("-")
    if not number.isdigit():
        raise ValueError(f"無法解析的 ROD 影像編號：{frame_id}")
    value = int(number)
    for mount_condition, first, last, name in EGO_MOUNTS:
        if mount_condition == condition and first <= value <= last:
            return name
    raise ValueError(f"{frame_id} 沒有記錄本車車身的位置")


def ego_mask(name: str, height: int = RAW_HEIGHT, width: int = RAW_WIDTH) -> np.ndarray:
    """Rasterize one template.

    Args:
        name: Key of :data:`EGO_TEMPLATES`.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        mask: Boolean array of shape ``(height, width)``, true on the ego body.

    Raises:
        KeyError: Unknown template.
    """
    points = np.array([[round(x * width), round(y * height)] for x, y in EGO_TEMPLATES[name]], dtype=np.int32)
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(canvas, [points], 1)
    return canvas.astype(bool)
