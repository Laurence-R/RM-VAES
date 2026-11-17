"""Reading and writing the JSON manifests the export CLIs produce."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    """Load one UTF-8 JSON file (manifest or config).

    Args:
        path: File to read.

    Returns:
        document: Parsed object.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, document: dict[str, Any]) -> None:
    """Write a manifest as indented UTF-8 JSON, creating the folder first.

    Args:
        path: Destination file.
        document: Object with ``protocol`` and ``images``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
