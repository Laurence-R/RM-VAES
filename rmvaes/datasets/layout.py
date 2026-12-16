"""Folder layout of the ROD release, relative to the data root.

The data root holds ``ROD/`` with the folders below. Its location differs
between machines, so it is always passed in.
"""

from __future__ import annotations

IMAGE_SETS: dict[str, tuple[str, str]] = {
    "rod-train": ("ROD/00Train-raws/00Train", "rod-raw"),
    "rod-valid": ("ROD/01Valid-raws/01Valid", "rod-raw"),
}
"""Cache name to ``(folder, decoder)``."""

ROD_TRAIN_ANNOTATIONS = "ROD/00Train-anno/00Train"
"""LabelMe JSON, one per official Train frame (``day-02000.json``)."""

ROD_VALID_ANNOTATIONS = "ROD/01Valid-anno/01Valid-txts"
"""Text lines ``class x1 y1 x2 y2``, one file per official Valid frame (``day-00000.txt``)."""
