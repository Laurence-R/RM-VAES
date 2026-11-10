"""Shared paths and manifest helpers for the LOD showcase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "showcase" / "lod_config.json"
FIXTURE_MANIFEST = ROOT / "showcase" / "fixture" / "manifest.json"
OUTPUT_DIR = ROOT / "showcase" / "output"
OUTPUT_MANIFEST = OUTPUT_DIR / "manifest.json"
SEGMENTER_WEIGHTS = ROOT / "yolo26n-sem-dark.pt"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

COCO_TO_LOD = {
    "motorcycle": "motorbike",
    "tv": "tvmonitor",
    "dining table": "diningtable",
}

RGB_DARK_WEIGHTS = "rgb-dark.pt"
OURS_WEIGHTS = "ours.pt"
LEFT_TITLE = "ldr-dark + rgb-dark 微調權重"
RIGHT_TITLE = "raw-dark + RM-VAES + ours 微調權重"
NO_MAP_NOTE = "尚無標註，不計算 mAP"


def load_config() -> dict[str, Any]:
    """Load the showcase path config.

    Returns:
        config: Parsed ``lod_config.json``.
    """
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve_repo_path(value: str) -> Path:
    """Resolve a config path against the repository root.

    Args:
        value: Absolute path, or path relative to the repository root.

    Returns:
        path: Absolute path.
    """
    path = Path(value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def load_document(path: Path) -> dict[str, Any]:
    """Load a manifest JSON file.

    Args:
        path: Manifest path.

    Returns:
        document: Parsed manifest with ``protocol`` and ``images``.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def active_manifest() -> tuple[Path, dict[str, Any]]:
    """Choose the exported manifest when it exists, otherwise the fixture.

    Returns:
        path: Manifest file that the page should read.
        document: Parsed manifest.
    """
    path = OUTPUT_MANIFEST if OUTPUT_MANIFEST.is_file() else FIXTURE_MANIFEST
    return path, load_document(path)


def map_class_name(name: str) -> str:
    """Map a COCO class name onto the LOD label set.

    Args:
        name: Class name from a detector checkpoint.

    Returns:
        lod_name: LOD name when a mapping exists, otherwise the original name.
    """
    return COCO_TO_LOD.get(name, name)


def format_map50(value: float | None) -> str:
    """Format one mAP@0.5 value for the page header.

    Args:
        value: Metric in ``[0, 1]``, or ``None`` when labels are absent.

    Returns:
        text: Three-decimal metric, or the no-annotation notice.
    """
    if value is None:
        return NO_MAP_NOTE
    return f"{float(value):.3f}"
