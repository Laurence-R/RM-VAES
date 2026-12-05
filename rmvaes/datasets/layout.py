"""Folder layout of the LOD and SBU-Shadow releases, relative to the data root.

The data root holds ``LOD/`` and ``SBU-shadow/`` with the folders below. Its location differs
between machines, so it is always passed in.
"""

from __future__ import annotations

IMAGE_SETS: dict[str, tuple[str, str]] = {
    "lod-rgb-dark": ("LOD/RGB_dark", "image"),
    "lod-raw-dark": ("LOD/RAW_dark", "image"),
}
"""Cache name to ``(folder, decoder)``."""

LOD_RAW_DARK_ANNOTATIONS = "LOD/RAW-dark-Annotations"

LOD_NORMAL: dict[str, str] = {"raw": "LOD/RAW_normal", "jpeg": "LOD/RGB_normal"}
"""Long exposures of the same scenes: ``RAW_normal/<id>.png`` (16-bit, converted like ``RAW_dark``
without the exposure ratio) and the camera's ``RGB_normal/<id>.JPG``. The normal frame of dark
frame ``n`` is ``n - 1`` (:func:`rmvaes.pairs.normal_id`)."""

SBU_SPLITS: dict[str, str] = {
    "train": "SBU-shadow/SBUTrain4KRecoveredSmall",
    "test": "SBU-shadow/SBU-Test",
}
"""SBU-Shadow split to its folder; each holds ``ShadowImages/*.jpg`` and ``ShadowMasks/*.png``."""
