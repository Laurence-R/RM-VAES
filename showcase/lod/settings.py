"""Paths, labels, and config for the LOD comparison page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rmvaes.paths import REPO_ROOT, SEGMENTER_WEIGHTS  # noqa: F401  (re-exported)
from showcase.common.manifest import load_json

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PACKAGE_DIR / "config.json"
FIXTURE_MANIFEST = PACKAGE_DIR / "fixture" / "manifest.json"
OUTPUT_DIR = REPO_ROOT / "showcase" / "output" / "lod"
OUTPUT_MANIFEST = OUTPUT_DIR / "manifest.json"
SERVER_PORT = 7860

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

RGB_DARK_WEIGHTS = "rgb-dark.pt"
OURS_WEIGHTS = "ours.pt"
LEFT_TITLE = "ldr-dark + rgb-dark 微調權重"
RIGHT_TITLE = "raw-dark + RM-VAES + ours 微調權重"
NO_MAP_NOTE = "尚無標註，不計算 mAP"
DEFAULT_LIMIT = 4
MAP_CONFIDENCE = 0.001
"""Detections are kept from this confidence for scoring; the page filters by ``conf``."""


def load_config() -> dict[str, Any]:
    """Load the page config.

    Returns:
        config: ``lod_images``, ``detector_weights``, and ``conf``.
    """
    return load_json(CONFIG_PATH)


def active_manifest() -> tuple[Path, dict[str, Any]]:
    """Choose the exported manifest when it exists, otherwise the fixture.

    Returns:
        path: Manifest file that the page should read.
        document: Parsed manifest.
    """
    path = OUTPUT_MANIFEST if OUTPUT_MANIFEST.is_file() else FIXTURE_MANIFEST
    return path, load_json(path)
