"""Build or verify the LOD list in ``data/splits/lod.json``.

    uv run python scripts/index_datasets.py --data-root D:/datasets
    uv run python scripts/make_splits.py build --data-root D:/datasets
    uv run python scripts/make_splits.py verify --data-root D:/datasets

Building needs the cache from ``index_datasets.py``; verifying only needs the data.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from rmvaes.datasets import manifest as lists
from rmvaes.datasets.layout import IMAGE_SETS, LOD_RAW_DARK_ANNOTATIONS
from rmvaes.datasets.splits import assign_blocks, chunk, guard_frames
from rmvaes.experiment.environment import file_sha256
from rmvaes.paths import REPO_ROOT, SPLITS_DIR

CACHE_DIR = REPO_ROOT / ".cache" / "dataset-index"

LOD_BLOCK = 25
LOD_RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}
LOD_GUARD = 5
SEED = 0


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="產生或驗證 LOD 清單")
    parser.add_argument("command", choices=["build", "verify"])
    parser.add_argument("--data-root", required=True, help="含 LOD/ 的資料夾")
    return parser.parse_args()


def cached_hashes(set_name: str) -> dict[str, str]:
    """Load file hashes from the index cache.

    Args:
        set_name: Key of ``IMAGE_SETS``.

    Returns:
        hashes: File name to SHA-256.

    Raises:
        FileNotFoundError: The cache has not been built.
    """
    path = CACHE_DIR / f"{set_name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"找不到索引 {path}，請先執行 scripts/index_datasets.py")
    stored = np.load(path)
    return {str(name): str(digest) for name, digest in zip(stored["names"], stored["sha256"])}


def split_class_deviation(splits: dict[str, list[dict[str, Any]]], labels: dict[int, list[str]]) -> float:
    """How far any class is from its split's share of frames, in the final lists.

    Args:
        splits: Split name to entries, after excluded frames are removed.
        labels: Frame number to the class name of each of its boxes.

    Returns:
        deviation: ``max |class share / frame share - 1|`` over splits and classes.
    """
    boxes = {name: Counter(c for e in entries for c in labels[int(e["id"])]) for name, entries in splits.items()}
    totals: Counter = sum(boxes.values(), Counter())
    frames = sum(len(entries) for entries in splits.values())
    return max(
        abs((boxes[name][c] / totals[c]) / (len(entries) / frames) - 1)
        for name, entries in splits.items()
        for c in totals
    )


def build_lod(data_root: Path) -> dict[str, Any]:
    """LOD: no official split, so blocks of consecutive frames are assigned to splits.

    The release names each short-exposure frame with an even number. The RAW and
    sRGB dark frames of one number share one annotation (the two annotation sets
    of the release hold identical boxes).

    Args:
        data_root: Folder holding ``LOD/``.

    Returns:
        manifest: List document for ``data/splits/lod.json``.
    """
    rgb_folder, raw_folder = IMAGE_SETS["lod-rgb-dark"][0], IMAGE_SETS["lod-raw-dark"][0]
    rgb = {int(Path(n).stem): (n, h) for n, h in cached_hashes("lod-rgb-dark").items()}
    raw = {int(Path(n).stem): (n, h) for n, h in cached_hashes("lod-raw-dark").items()}
    if set(rgb) != set(raw):
        raise ValueError("RGB-dark 與 RAW-dark 的編號不一致")
    labels: dict[int, list[str]] = {}
    for number in sorted(raw):
        tree = ET.parse(data_root / LOD_RAW_DARK_ANNOTATIONS / f"{number}.xml")
        labels[number] = [str(item.findtext("name")) for item in tree.getroot().findall("object")]
    blocks = chunk(list(raw), LOD_BLOCK)
    assignment, deviation = assign_blocks(blocks, labels, LOD_RATIOS, SEED, guard=LOD_GUARD, protected="test")
    split_of = {number: assignment[i] for i, block in enumerate(blocks) for number in block}
    group_of = {number: f"block-{i:03d}" for i, block in enumerate(blocks) for number in block}
    near = guard_frames(split_of, "test", LOD_GUARD)

    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in LOD_RATIOS}
    for number in sorted(raw):
        if number in near:
            continue
        label = f"{LOD_RAW_DARK_ANNOTATIONS}/{number}.xml"
        splits[split_of[number]].append(
            {
                "id": str(number),
                "condition": "dark",
                "group": group_of[number],
                "files": {
                    f"{rgb_folder}/{rgb[number][0]}": rgb[number][1],
                    f"{raw_folder}/{raw[number][0]}": raw[number][1],
                    label: file_sha256(data_root / label),
                },
            }
        )
    final = split_class_deviation(splits, labels)
    if abs(final - deviation) > 1e-9:
        raise ValueError(f"切分評分不一致：{deviation} 與 {final}")
    rules = {
        "tune_split": "val",
        "assignment": (
            f"blocks of {LOD_BLOCK} consecutive frames, ratios {LOD_RATIOS}, "
            "class-balanced on the lists left after the guard"
        ),
        "worst_class_deviation": round(final, 4),
        "guard": f"train/val frames within {LOD_GUARD} positions of a test frame are excluded",
        "group": "the block; the unit for block bootstrap",
        "seed": SEED,
    }
    return {"dataset": "lod", "rules": rules, "splits": splits, "excluded": {"guard": [str(n) for n in sorted(near)]}}


def main() -> None:
    """Build one list file, or verify the data on disk against it."""
    args = parse_args()
    data_root = Path(args.data_root)
    target = SPLITS_DIR / "lod.json"
    if args.command == "verify":
        problems = lists.verify(lists.load(target), data_root)
        for message in problems[:20]:
            print(message)
        print(f"共 {len(problems)} 個問題" if problems else "全部相符")
        sys.exit(1 if problems else 0)
    if target.exists():
        sys.exit(f"{target} 已存在。清單定案後不重切（CLAUDE.md 規則 7）")
    document = build_lod(data_root)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    target.write_text(lists.dumps(document), encoding="utf-8", newline="\n")
    for name, entries in document["splits"].items():
        by_condition = dict(sorted(Counter(e["condition"] for e in entries).items()))
        print(f"{name}: {len(entries)} 張 {by_condition}")
    print(f"排除（guard）: {len(document['excluded']['guard'])} 張")
    print(f"已寫入 {target}\nSHA-256 {file_sha256(target)}")


if __name__ == "__main__":
    main()
