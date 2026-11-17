"""Pair ``ldr-dark`` and ``raw-dark`` images by their leading number."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rmvaes.paths import resolve_repo_path
from showcase.lod.settings import IMAGE_EXTENSIONS, load_config

_LEADING_NUMBER = re.compile(r"^(\d+)")


def pair_key(path: Path) -> str:
    """Return the leading image number, or the full stem when there is none.

    Roboflow names look like ``1032_JPG.rf.<hash>.jpg``. The HDR file for that
    image is ``1032.png``, so pairing uses the leading number.

    Args:
        path: Image path in ``ldr-dark`` or ``raw-dark``.

    Returns:
        key: Leading digits, or ``path.stem`` when the name does not start with digits.
    """
    match = _LEADING_NUMBER.match(path.stem)
    if match is None:
        return path.stem
    return match.group(1)


def _sorted_keys(keys: set[str]) -> list[str]:
    """Sort numeric pair keys in numeric order.

    Args:
        keys: Pair keys.

    Returns:
        ordered: Digits first, compared as integers, then any other keys.
    """
    def sort_key(value: str) -> tuple[int, int | str]:
        if value.isdigit():
            return (0, int(value))
        return (1, value)

    return sorted(keys, key=sort_key)


def index_images(folder: Path) -> tuple[dict[str, Path], list[str]]:
    """Index direct image files by their leading number.

    Args:
        folder: ``ldr-dark`` or ``raw-dark``.

    Returns:
        indexed: Pair-key to path mapping.
        problems: Duplicate-number messages. Empty when the folder is consistent.
    """
    indexed: dict[str, Path] = {}
    problems: list[str] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = pair_key(path)
        previous = indexed.get(key)
        if previous is not None:
            problems.append(f"編號重複：{previous} 與 {path}")
            continue
        indexed[key] = path
    return indexed, problems


def pair_folders(
    ldr_dir: Path,
    raw_dir: Path,
) -> tuple[list[tuple[str, Path, Path]], list[str]]:
    """Pair LDR and RAW images that share a leading number.

    Args:
        ldr_dir: ``ldr-dark`` directory.
        raw_dir: ``raw-dark`` directory.

    Returns:
        pairs: ``(number, ldr_path, raw_path)`` sorted by that number.
        problems: Unpaired files and duplicate numbers. Empty when every number matches.
    """
    ldr_index, problems = index_images(ldr_dir)
    raw_index, raw_problems = index_images(raw_dir)
    problems.extend(raw_problems)

    only_ldr = _sorted_keys(set(ldr_index) - set(raw_index))
    only_raw = _sorted_keys(set(raw_index) - set(ldr_index))
    for key in only_ldr:
        problems.append(f"只有 ldr-dark：{ldr_index[key]}")
    for key in only_raw:
        problems.append(f"只有 raw-dark：{raw_index[key]}")

    pairs = [
        (key, ldr_index[key], raw_index[key])
        for key in _sorted_keys(set(ldr_index) & set(raw_index))
    ]
    if not pairs and not problems:
        problems.append(f"資料夾裡沒有可配對的影像：{ldr_dir}")
    return pairs, problems


def paired_image_count(config: dict[str, Any] | None = None) -> int:
    """Count LDR and RAW images that share a leading number.

    Args:
        config: Parsed ``config.json``. Loaded when omitted.

    Returns:
        count: Pairs the export can run. ``0`` when a folder is missing.
    """
    parsed = load_config() if config is None else config
    lod_images = resolve_repo_path(str(parsed["lod_images"]))
    ldr_dir = lod_images / "ldr-dark"
    raw_dir = lod_images / "raw-dark"
    if not ldr_dir.is_dir() or not raw_dir.is_dir():
        return 0
    pairs, _problems = pair_folders(ldr_dir, raw_dir)
    return len(pairs)
