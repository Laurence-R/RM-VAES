"""LOD dataset: pair ``ldr-dark`` and ``raw-dark`` images by their leading number."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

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


def read_voc_boxes(path: Path) -> list[tuple[str, list[float]]]:
    """Read one Pascal VOC annotation of the LOD release.

    The RAW-dark and RGB-dark annotation sets of the release hold identical
    boxes. No object in the release is marked ``difficult``; the flag is not used.

    Args:
        path: ``.xml`` annotation.

    Returns:
        boxes: ``(class, [xmin, ymin, xmax, ymax])`` in pixels of the 1200 x 800 image.
    """
    root = ET.parse(path).getroot()
    boxes: list[tuple[str, list[float]]] = []
    for item in root.findall("object"):
        box = item.find("bndbox")
        values = [float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((str(item.findtext("name")), values))
    return boxes
