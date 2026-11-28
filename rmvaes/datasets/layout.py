"""Folder layout of the original dataset releases, relative to the data root.

The data root holds ``ROD/`` and ``LOD/`` as unpacked from their downloads. Its
location differs between machines, so it is always passed in.
"""

from __future__ import annotations

IMAGE_SETS: dict[str, tuple[str, str]] = {
    "rod-train": ("ROD/00Train-raws/00Train", "rod-raw"),
    "rod-valid": ("ROD/01Valid-raws/01Valid", "rod-raw"),
    # Bright long exposures are only used to group LOD frames into scenes.
    "lod-rgb-normal": ("LOD/RGB_normal/RGB_normal", "image"),
    "lod-rgb-dark": ("LOD/RGB_Dark/RGB_Dark", "image"),
    "lod-raw-dark": ("LOD/RAW_Dark-001/RAW_Dark", "image"),
}
"""Cache name to ``(folder, decoder)``."""

ROD_TRAIN_ANNOTATIONS = "ROD/00Train-anno/00Train"
ROD_VALID_ANNOTATIONS = "ROD/01Valid-anno/01Valid-txts"
LOD_RGB_DARK_ANNOTATIONS = "LOD/RGB-dark-Annotations/RGB-dark-Annotations"
LOD_RAW_DARK_ANNOTATIONS = "LOD/RAW-dark-Annotations/RAW-dark-Annotations"
