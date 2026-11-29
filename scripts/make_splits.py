"""Build or verify the dataset lists in ``data/splits/``.

    uv run python scripts/index_datasets.py --data-root E:/datasets
    uv run python scripts/make_splits.py build --data-root E:/datasets --dataset rod
    uv run python scripts/make_splits.py verify --data-root E:/datasets --dataset rod

``--dataset lod`` works the same way. ``guard --dataset lod`` writes the file list of the
LOD guard frames to ``lod-guard.json``.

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
from rmvaes.datasets.layout import (
    IMAGE_SETS,
    LOD_RAW_DARK_ANNOTATIONS,
    ROD_TRAIN_ANNOTATIONS,
    ROD_VALID_ANNOTATIONS,
)
from rmvaes.datasets.splits import (
    assign_blocks,
    chunk,
    group_by_offset,
    guard_frames,
    pick_tuning_blocks,
    within_guard,
)
from rmvaes.experiment.environment import file_sha256
from rmvaes.paths import REPO_ROOT, SPLITS_DIR

CACHE_DIR = REPO_ROOT / ".cache" / "dataset-index"

ROD_GUARD = 100
ROD_TUNE_BLOCKS = 10
ROD_TUNE_LENGTH = 20
ROD_GROUP_SIZE = 100
LOD_BLOCK = 25
LOD_RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}
LOD_GUARD = 5
SEED = 0


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="產生或驗證資料集清單")
    parser.add_argument("command", choices=["build", "verify", "guard"])
    parser.add_argument("--data-root", required=True, help="含 ROD/ 與 LOD/ 的資料夾")
    parser.add_argument("--dataset", required=True, choices=["rod", "lod"])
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


def build_rod(data_root: Path) -> dict[str, Any]:
    """ROD: test is the official Valid set; tuning frames come from official Train.

    Train frames within ``ROD_GUARD`` ids of any Valid frame are excluded,
    because the official split cuts through continuous recordings.

    Args:
        data_root: Folder holding ``ROD/``.

    Returns:
        manifest: List document for ``data/splits/rod.json``.
    """
    sources = {
        "train": (IMAGE_SETS["rod-train"][0], ROD_TRAIN_ANNOTATIONS, ".json", cached_hashes("rod-train")),
        "valid": (IMAGE_SETS["rod-valid"][0], ROD_VALID_ANNOTATIONS, ".txt", cached_hashes("rod-valid")),
    }
    frames: dict[str, dict[str, list[int]]] = {split: {"day": [], "night": []} for split in sources}
    for split, (_, _, _, hashes) in sources.items():
        for name in hashes:
            condition, number = Path(name).stem.split("-")
            frames[split][condition].append(int(number))

    def entry(split: str, condition: str, number: int, group: str) -> dict[str, Any]:
        images, annotations, suffix, hashes = sources[split]
        stem = f"{condition}-{number:05d}"
        label = f"{annotations}/{stem}{suffix}"
        return {
            "id": stem,
            "condition": condition,
            "group": group,
            "files": {f"{images}/{stem}.raw": hashes[f"{stem}.raw"], label: file_sha256(data_root / label)},
        }

    splits: dict[str, list[dict[str, Any]]] = {"test": [], "tune": []}
    excluded: list[str] = []
    for condition in ("day", "night"):
        valid = sorted(frames["valid"][condition])
        groups = group_by_offset(valid, ROD_GROUP_SIZE)
        splits["test"] += [entry("valid", condition, n, f"{condition}-{groups[n]:03d}") for n in valid]
        protected = np.array(valid, dtype=np.int64)
        near = {n for n in frames["train"][condition] if within_guard(n, protected, ROD_GUARD)}
        excluded += [f"{condition}-{n:05d}" for n in sorted(near)]
        eligible = [n for n in frames["train"][condition] if n not in near]
        runs = pick_tuning_blocks(eligible, ROD_TUNE_BLOCKS, ROD_TUNE_LENGTH, SEED)
        for index, run in enumerate(runs):
            splits["tune"] += [entry("train", condition, n, f"{condition}-tune-{index:02d}") for n in run]
    rules = {
        "tune_split": "tune",
        "test": "official Valid, unchanged",
        "tune": f"{ROD_TUNE_BLOCKS} runs of {ROD_TUNE_LENGTH} consecutive official Train frames per condition",
        "guard": f"official Train frames within {ROD_GUARD} ids of a Valid frame are excluded",
        "group": f"test frames in spans of {ROD_GROUP_SIZE} ids; the unit for block bootstrap",
        "seed": SEED,
    }
    return {"dataset": "rod", "rules": rules, "splits": splits, "excluded": {"guard": excluded}}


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
    of the release hold identical boxes). Tuning for experiment A uses ``val``.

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
    assignment, deviation = assign_blocks(blocks, labels, LOD_RATIOS, SEED)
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
    rules = {
        "tune_split": "val",
        "assignment": f"blocks of {LOD_BLOCK} consecutive frames, ratios {LOD_RATIOS}, class-balanced",
        "worst_class_deviation_before_guard": round(deviation, 4),
        "worst_class_deviation_after_guard": round(split_class_deviation(splits, labels), 4),
        "guard": f"train/val frames within {LOD_GUARD} positions of a test frame are excluded",
        "group": "the block; the unit for block bootstrap",
        "seed": SEED,
    }
    return {"dataset": "lod", "rules": rules, "splits": splits, "excluded": {"guard": [str(n) for n in sorted(near)]}}


def build_lod_guard(data_root: Path, committed: Path) -> dict[str, Any]:
    """File list of the frames ``lod.json`` excludes as guard.

    ``lod.json`` names them without files. This rebuilds the LOD list in memory,
    requires it to equal the committed one, and only then lists the guard
    frames with the same rules.

    Args:
        data_root: Folder holding ``LOD/``.
        committed: The frozen ``lod.json``.

    Returns:
        manifest: List document for ``data/splits/lod-guard.json``.

    Raises:
        ValueError: The rebuilt list differs from the committed one.
    """
    rebuilt = build_lod(data_root)
    if lists.dumps(rebuilt) != committed.read_text(encoding="utf-8"):
        raise ValueError("重建的 LOD 清單和 data/splits/lod.json 不同，不能產生 guard 清單")
    rgb_folder, raw_folder = IMAGE_SETS["lod-rgb-dark"][0], IMAGE_SETS["lod-raw-dark"][0]
    rgb = {int(Path(n).stem): (n, h) for n, h in cached_hashes("lod-rgb-dark").items()}
    raw = {int(Path(n).stem): (n, h) for n, h in cached_hashes("lod-raw-dark").items()}
    blocks = chunk(list(raw), LOD_BLOCK)
    group_of = {number: f"block-{i:03d}" for i, block in enumerate(blocks) for number in block}
    known = {int(e["id"]): e["group"] for entries in rebuilt["splits"].values() for e in entries}
    if any(group_of[number] != group for number, group in known.items()):
        raise ValueError("區塊編號和清單不一致")
    entries = []
    for name in rebuilt["excluded"]["guard"]:
        number = int(name)
        label = f"{LOD_RAW_DARK_ANNOTATIONS}/{number}.xml"
        files = {
            f"{rgb_folder}/{rgb[number][0]}": rgb[number][1],
            f"{raw_folder}/{raw[number][0]}": raw[number][1],
            label: file_sha256(data_root / label),
        }
        entries.append({"id": name, "condition": "dark", "group": group_of[number], "files": files})
    rules = {
        "source": "the frames lod.json excludes as guard; lod.json is unchanged",
        "use": "only experiment A 'all-but-val'; never for training or for the LOD test set",
    }
    return {"dataset": "lod", "rules": rules, "splits": {"guard": entries}, "excluded": {"guard": []}}


def main() -> None:
    """Build one list file, or verify the data on disk against it."""
    args = parse_args()
    data_root = Path(args.data_root)
    target = SPLITS_DIR / f"{args.dataset}.json"
    if args.command == "guard":
        if args.dataset != "lod":
            sys.exit("guard 清單只用於 LOD")
        guard = SPLITS_DIR / "lod-guard.json"
        if guard.exists():
            sys.exit(f"{guard} 已存在，不覆蓋")
        document = build_lod_guard(data_root, target)
        guard.write_text(lists.dumps(document), encoding="utf-8", newline="\n")
        print(f"guard: {len(document['splits']['guard'])} 張\n已寫入 {guard}\nSHA-256 {file_sha256(guard)}")
        return
    if args.command == "verify":
        problems = lists.verify(lists.load(target), data_root)
        for message in problems[:20]:
            print(message)
        print(f"共 {len(problems)} 個問題" if problems else "全部相符")
        sys.exit(1 if problems else 0)
    document = {"rod": build_rod, "lod": build_lod}[args.dataset](data_root)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    target.write_text(lists.dumps(document), encoding="utf-8", newline="\n")
    for name, entries in document["splits"].items():
        by_condition = dict(sorted(Counter(e["condition"] for e in entries).items()))
        print(f"{name}: {len(entries)} 張 {by_condition}")
    print(f"排除（guard）: {len(document['excluded']['guard'])} 張")
    print(f"已寫入 {target}\nSHA-256 {file_sha256(target)}")


if __name__ == "__main__":
    main()
