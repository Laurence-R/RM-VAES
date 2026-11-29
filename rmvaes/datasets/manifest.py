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


ALL_BUT_VAL = "all-but-val"
"""LOD only: every frame not used for tuning, including the frames excluded as guard."""


def select(directory: Path, dataset: str, split: str) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    """Pick the frames of one evaluation set.

    ``all-but-val`` on LOD is train, test, and the guard frames of
    ``lod-guard.json``, in frame-number order. Experiment A trains nothing, so
    none of them was used to choose settings.

    Args:
        directory: Folder holding the lists.
        dataset: ``rod`` or ``lod``.
        split: A split of the list, or ``all-but-val`` for LOD.

    Returns:
        entries: Frames to evaluate.
        files: Record label to the list files the frames came from.

    Raises:
        KeyError: ``split`` is not in the list.
        ValueError: ``all-but-val`` was asked for another dataset, or the lists overlap.
    """
    path = directory / f"{dataset}.json"
    files = {"split_list": path}
    splits = load(path)["splits"]
    if split != ALL_BUT_VAL:
        return splits[split], files
    if dataset != "lod":
        raise ValueError(f"{ALL_BUT_VAL} 只用於 LOD")
    files["guard_list"] = directory / "lod-guard.json"
    entries = splits["train"] + splits["test"] + load(files["guard_list"])["splits"]["guard"]
    ids = [entry["id"] for entry in entries]
    if len(set(ids)) != len(ids) or set(ids) & {entry["id"] for entry in splits["val"]}:
        raise ValueError("清單之間有重複的影像")
    return sorted(entries, key=lambda entry: int(entry["id"])), files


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
