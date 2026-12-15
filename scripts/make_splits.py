"""Build or verify a dataset list in ``data/splits/<dataset>.json``.

    uv run python scripts/index_datasets.py --data-root E:/datasets --sets rod-train rod-valid
    uv run python scripts/make_splits.py build --data-root E:/datasets --dataset rod
    uv run python scripts/make_splits.py verify --data-root E:/datasets --dataset rod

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
from rmvaes.datasets import rod
from rmvaes.datasets.layout import (
    IMAGE_SETS,
    LOD_RAW_DARK_ANNOTATIONS,
    ROD_TRAIN_ANNOTATIONS,
    ROD_VALID_ANNOTATIONS,
)
from rmvaes.datasets.splits import assign_blocks, chunk, within_guard
from rmvaes.experiment.environment import file_sha256
from rmvaes.paths import REPO_ROOT, SPLITS_DIR

CACHE_DIR = REPO_ROOT / ".cache" / "dataset-index"

LOD_BLOCK = 10
# Train + val = 1800 and test = 430, the sizes RAW-Adapter and later LOD papers use.
LOD_SIZES = {"train": 1600, "val": 200, "test": 430}
SEED = 0

# ROD (#100). The guard and val size are chosen in docs/STATUS.md (2026-12-13).
ROD_GUARD = 100
ROD_VAL_FRACTION = 0.1
ROD_GROUP_SIZE = 100


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="產生或驗證資料集清單")
    parser.add_argument("command", choices=["build", "verify"])
    parser.add_argument("--data-root", required=True, help="含 ROD/、LOD/ 的資料夾")
    parser.add_argument("--dataset", choices=["lod", "rod"], default="lod", help="哪一個資料集，預設 lod")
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
    total = sum(LOD_SIZES.values())
    if len(raw) != total or total % LOD_BLOCK:
        raise ValueError(f"LOD 應有 {total} 張且能整除成 {LOD_BLOCK} 張一塊，實際 {len(raw)} 張")
    blocks = chunk(list(raw), LOD_BLOCK)
    ratios = {name: size / total for name, size in LOD_SIZES.items()}
    assignment, deviation = assign_blocks(blocks, labels, ratios, SEED)
    split_of = {number: assignment[i] for i, block in enumerate(blocks) for number in block}
    group_of = {number: f"block-{i:03d}" for i, block in enumerate(blocks) for number in block}

    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in LOD_SIZES}
    for number in sorted(raw):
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
            f"blocks of {LOD_BLOCK} consecutive frames, sizes {LOD_SIZES} "
            "(train + val = 1800, test = 430 as in RAW-Adapter), class-balanced, no frame excluded"
        ),
        "worst_class_deviation": round(final, 4),
        "group": "the block; the unit for block bootstrap",
        "seed": SEED,
    }
    return {"dataset": "lod", "rules": rules, "splits": splits, "excluded": {}}


def build_rod(data_root: Path) -> dict[str, Any]:
    """ROD: test is the official Valid set; val is the last stretch of official Train.

    Frame numbers are consecutive samples of driving video (#100), so frames are
    never split one by one. Per condition (day, night): the official Valid
    frames are the test set, unchanged; official Train frames within
    ``ROD_GUARD`` numbers of a test frame are left out; the last
    ``ROD_VAL_FRACTION`` of the remaining Train frames (highest numbers) become
    val, and the ``ROD_GUARD`` numbers before val are left out too.

    Args:
        data_root: Folder holding ``ROD/``.

    Returns:
        manifest: List document for ``data/splits/rod.json``.

    Raises:
        ValueError: Train and Valid share a frame, or a label file cannot be read.
    """
    sources = {
        "train": (IMAGE_SETS["rod-train"][0], ROD_TRAIN_ANNOTATIONS, ".json", cached_hashes("rod-train")),
        "test": (IMAGE_SETS["rod-valid"][0], ROD_VALID_ANNOTATIONS, ".txt", cached_hashes("rod-valid")),
    }
    numbers: dict[str, dict[str, list[int]]] = {source: {c: [] for c in rod.CONDITIONS} for source in sources}
    for source, (_, _, _, hashes) in sources.items():
        for name in hashes:
            condition, number = rod.parse_stem(Path(name).stem)
            numbers[source][condition].append(number)

    labels: dict[str, list[str]] = {}

    def entry(source: str, condition: str, number: int) -> dict[str, Any]:
        images, annotations, suffix, hashes = sources[source]
        stem = rod.frame_stem(condition, number)
        label = f"{annotations}/{stem}{suffix}"
        labels[stem] = [name for name, _ in rod.read_boxes(data_root / label)]
        return {
            "id": stem,
            "condition": condition,
            "group": f"{condition}-{number // ROD_GROUP_SIZE:03d}",
            "files": {f"{images}/{stem}.raw": hashes[f"{stem}.raw"], label: file_sha256(data_root / label)},
        }

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    excluded: dict[str, list[str]] = {"test_guard": [], "val_guard": []}
    for condition in rod.CONDITIONS:
        test = sorted(numbers["test"][condition])
        official_train = sorted(numbers["train"][condition])
        if set(test) & set(official_train):
            raise ValueError(f"官方 Train 與 Valid 有重複的 {condition} 影像")
        near_test = {n for n in official_train if within_guard(n, np.array(test), ROD_GUARD)}
        rest = [n for n in official_train if n not in near_test]
        val = rest[-round(ROD_VAL_FRACTION * len(rest)) :]
        near_val = {n for n in rest if n < val[0] and within_guard(n, np.array(val), ROD_GUARD)}
        train = [n for n in rest if n < val[0] and n not in near_val]
        splits["train"] += [entry("train", condition, n) for n in train]
        splits["val"] += [entry("train", condition, n) for n in val]
        splits["test"] += [entry("test", condition, n) for n in test]
        excluded["test_guard"] += [rod.frame_stem(condition, n) for n in sorted(near_test)]
        excluded["val_guard"] += [rod.frame_stem(condition, n) for n in sorted(near_val)]
    for name, entries in splits.items():
        boxes = Counter(c for e in entries for c in labels[e["id"]])
        total = sum(boxes.values())
        shares = ", ".join(f"{c} {boxes[c] / total:.3f}" for c in rod.CLASSES)
        print(f"{name}: {len(entries)} 張、{total} 個框（{shares}）")
    rules = {
        "tune_split": "val",
        "test": "official Valid, unchanged",
        "val": f"per condition, the last {ROD_VAL_FRACTION:.0%} of the official Train frames left after the test guard",
        "guard": f"official Train frames within {ROD_GUARD} numbers of a test or val frame are excluded",
        "group": f"spans of {ROD_GROUP_SIZE} frame numbers per condition; the unit for block bootstrap",
    }
    return {"dataset": "rod", "rules": rules, "splits": splits, "excluded": excluded}


def main() -> None:
    """Build one list file, or verify the data on disk against it."""
    args = parse_args()
    data_root = Path(args.data_root)
    target = SPLITS_DIR / f"{args.dataset}.json"
    if args.command == "verify":
        problems = lists.verify(lists.load(target), data_root)
        for message in problems[:20]:
            print(message)
        print(f"共 {len(problems)} 個問題" if problems else "全部相符")
        sys.exit(1 if problems else 0)
    if target.exists():
        sys.exit(f"{target} 已存在。清單定案後不重切（CLAUDE.md 規則 7）")
    document = build_rod(data_root) if args.dataset == "rod" else build_lod(data_root)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    target.write_text(lists.dumps(document), encoding="utf-8", newline="\n")
    for name, entries in document["splits"].items():
        by_condition = dict(sorted(Counter(e["condition"] for e in entries).items()))
        print(f"{name}: {len(entries)} 張 {by_condition}")
    print(f"已寫入 {target}\nSHA-256 {file_sha256(target)}")


if __name__ == "__main__":
    main()
