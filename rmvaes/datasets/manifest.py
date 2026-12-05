"""Read, write, and verify the committed dataset lists in ``data/splits/``.

A list names every frame of every split together with the SHA-256 of each file
it uses, with paths relative to the data root. That is enough to check, on any
machine, that a downloaded dataset is the one the results were measured on.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rmvaes.experiment.environment import file_sha256


def dumps(manifest: Mapping[str, Any]) -> str:
    """Serialize a list deterministically, one frame per line so diffs stay readable.

    Args:
        manifest: ``dataset``, ``rules``, ``splits`` (name to entries), and ``excluded``.

    Returns:
        text: JSON document ending with a newline.
    """

    def compact(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    splits = []
    for name, entries in manifest["splits"].items():
        rows = ",\n".join(f"      {compact(entry)}" for entry in entries)
        splits.append(f"    {compact(name)}: [\n{rows}\n    ]")
    return (
        "{\n"
        f'  "dataset": {compact(manifest["dataset"])},\n'
        f'  "rules": {compact(manifest["rules"])},\n'
        '  "splits": {\n' + ",\n".join(splits) + "\n  },\n"
        f'  "excluded": {compact(manifest["excluded"])}\n'
        "}\n"
    )


def load(path: Path) -> dict[str, Any]:
    """Read a list file.

    Args:
        path: JSON file written with :func:`dumps`.

    Returns:
        manifest: Parsed document.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def verify(manifest: Mapping[str, Any], data_root: Path, split: str | None = None) -> list[str]:
    """Check that the files on disk are the ones the list was built from.

    Args:
        manifest: Parsed list.
        data_root: Folder holding the unpacked datasets.
        split: Check one split only. All splits when ``None``.

    Returns:
        problems: One message per missing or changed file. Empty when all match.

    Raises:
        KeyError: ``split`` is not in the list.
    """
    names = [split] if split else list(manifest["splits"])
    problems: list[str] = []
    for name in names:
        for entry in manifest["splits"][name]:
            for relative, expected in entry["files"].items():
                path = data_root / relative
                if not path.is_file():
                    problems.append(f"缺少檔案：{relative}")
                elif file_sha256(path) != expected:
                    problems.append(f"內容不同：{relative}")
    return problems
