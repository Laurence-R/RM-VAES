"""Paths and config for the ROD night-RAW page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rmvaes.paths import REPO_ROOT, SEGMENTER_WEIGHTS  # noqa: F401  (re-exported)
from showcase.common.manifest import load_json

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PACKAGE_DIR / "config.json"
OUTPUT_DIR = REPO_ROOT / "showcase" / "output" / "rod"
OUTPUT_MANIFEST = OUTPUT_DIR / "manifest.json"
SERVER_PORT = 7861
DEFAULT_LIMIT = 1


def load_rod_config() -> dict[str, Any]:
    """Load the page config.

    Returns:
        config: ``rod_images``, ``detector_weights``, and ``conf``.

    Raises:
        FileNotFoundError: The config file is missing.
    """
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"缺少設定：{CONFIG_PATH}")
    return load_json(CONFIG_PATH)
