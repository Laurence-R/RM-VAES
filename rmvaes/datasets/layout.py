"""Folder layout of the LOD release, relative to the data root.

The data root holds ``LOD/`` with the folders below. Its location differs
between machines, so it is always passed in.
"""

from __future__ import annotations

IMAGE_SETS: dict[str, tuple[str, str]] = {
    "lod-rgb-dark": ("LOD/RGB_dark", "image"),
    "lod-raw-dark": ("LOD/RAW_dark", "image"),
}
"""Cache name to ``(folder, decoder)``."""

LOD_RAW_DARK_ANNOTATIONS = "LOD/RAW-dark-Annotations"
