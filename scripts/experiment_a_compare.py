"""Experiment A: confidence intervals of one run's methods and of the differences between them.

    uv run python scripts/experiment_a_compare.py --data-root E:/datasets \\
        --source runs/<date>-<name> --name <name>-ci --workers 10

Reads the predictions a run of ``experiment_a.py`` saved, scores them again,
and requires the result to equal that run's ``metrics.json`` before going on.
Then a paired block bootstrap resamples the groups of the data list, with the
same draws for every method. The output is its own run folder. Labels are
``<method>/<white point>/<subset>`` and
``<method>-minus-<method>/<white point>/<subset>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from rmvaes.datasets import manifest as lists
from rmvaes.datasets import rod
from rmvaes.datasets.lod import read_voc_boxes
from rmvaes.eval.detection import ROD_IGNORED
from rmvaes.eval.metrics import (
    MatchTable,
    block_weights,
    bootstrap_map,
    build_match_table,
    percentile_interval,
    score_table,
)
from rmvaes.experiment import start_run
from rmvaes.experiment.environment import file_sha256
from rmvaes.paths import RUNS_DIR, SPLITS_DIR

COMPARISONS = (
    ("l-r", "baseline"),
    ("l-r", "clahe"),
    ("l-r", "reinhard"),
    ("clahe", "baseline"),
    ("reinhard", "baseline"),
    ("linear", "baseline"),
)
METRICS = ("map50", "map50_95")
LEVEL = 0.95
SAME_SCORE = 1e-9


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="實驗 A：方法與方法間差距的信賴區間（成對 block bootstrap）")
    parser.add_argument("--data-root", required=True, help="含 ROD/ 與 LOD/ 的資料夾")
    parser.add_argument("--source", required=True, help="experiment_a.py 產生的 run 資料夾")
    parser.add_argument("--name", required=True, help="run 名稱")
    parser.add_argument("--draws", type=int, default=1000, help="重抽次數")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="平行的行程數")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR), help="run 資料夾的上層；試跑請指到暫存區")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    """Read one JSON file.

    Args:
        path: UTF-8 JSON file.

    Returns:
        document: Parsed value.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def read_truth(root: Path, dataset: str, entry: dict[str, Any], classes: list[str]) -> dict[str, Any]:
    """Read the annotation of one frame and confirm it is the file in the list.

    Args:
        root: Data root.
        dataset: ``rod`` or ``lod``.
        entry: List entry.
        classes: Scored class names of the source run.

    Returns:
        truth: ``gt`` and ``ignore`` as :func:`~rmvaes.eval.metrics.build_match_table` takes them.

    Raises:
        ValueError: The annotation differs from the list.
    """
    suffixes = (".json", ".txt") if dataset == "rod" else (".xml",)
    path = next(p for p in entry["files"] if p.lower().endswith(suffixes))
    if file_sha256(root / path) != entry["files"][path]:
        raise ValueError(f"檔案內容和清單不同：{path}")
    if dataset == "lod":
        return {"gt": read_voc_boxes(root / path), "ignore": []}
    boxes = rod.read_boxes(root / path)
    return {
        "gt": [(name, box) for name, box in boxes if name in classes],
        "ignore": [box for name, box in boxes if name in ROD_IGNORED],
    }


def read_predictions(path: Path, ids: list[str]) -> list[list[tuple[str, float, list[float]]]]:
    """Read the predictions one (method, white point) pair saved.

    Args:
        path: ``.npz`` written by ``experiment_a.py``.
        ids: Expected frame ids in order.

    Returns:
        predictions: Per frame, ``(COCO class, confidence, xyxy)`` in the saved order.

    Raises:
        ValueError: The file covers other frames.
    """
    with np.load(path) as stored:
        data = {key: stored[key] for key in ("ids", "image", "name", "score", "box")}
    if data["ids"].tolist() != ids:
        raise ValueError(f"{path.name} 的影像和清單不同")
    output: list[list[tuple[str, float, list[float]]]] = [[] for _ in ids]
    rows = zip(data["image"].tolist(), data["name"].tolist(), data["score"].tolist(), data["box"].tolist())
    for index, name, score, box in rows:
        output[index].append((name, score, box))
    return output


def main() -> None:
    """Rescore a finished run, bootstrap it, and record the intervals."""
    args = parse_args()
    source = Path(args.source)
    info = read_json(source / "run.json")
    if info["status"] != "finished":
        raise SystemExit(f"來源 run 沒有完成：{info['status']}")
    config = read_json(source / "config.json")
    recorded = read_json(source / "metrics.json")
    entries, list_files = lists.select(SPLITS_DIR, config["dataset"], config["split"])
    if config["limit"]:
        entries = entries[: config["limit"]]
    if len(entries) != config["frames"]:
        raise SystemExit(f"清單有 {len(entries)} 張，來源 run 是 {config['frames']} 張")
    recorded_lists = read_json(source / "environment.json")["files"]
    for label, path in list_files.items():
        if recorded_lists[label]["sha256"] != file_sha256(path):
            raise SystemExit(f"清單和來源 run 用的不同：{path.name}")
    ids = [entry["id"] for entry in entries]
    classes, mapping = config["scored_classes"], config["class_map"]
    subsets = {"all": list(range(len(entries)))}
    if config["dataset"] == "rod":
        for condition in ("day", "night"):
            members = [i for i, entry in enumerate(entries) if entry["condition"] == condition]
            if members:
                subsets[condition] = members
    methods, points = config["methods"], config["white_points"]
    prediction_files = {
        (method, point): source / "predictions" / f"{method}_{point}.npz" for method in methods for point in points
    }
    files = dict(list_files)
    files.update({f"predictions/{path.name}": path for path in prediction_files.values()})
    settings = {
        "experiment": "A-compare",
        "source_run": source.name,
        "dataset": config["dataset"],
        "split": config["split"],
        "frames": len(entries),
        "methods": methods,
        "white_points": points,
        "comparisons": [f"{a}-minus-{b}" for a, b in COMPARISONS if a in methods and b in methods],
        "draws": args.draws,
        "seed": args.seed,
        "level": LEVEL,
        "primary_metric": "map50_95",
    }
    with start_run(
        name=args.name, experiment="experiment-a", config=settings, files=files, runs_dir=Path(args.runs_dir)
    ) as run:
        truth = [read_truth(Path(args.data_root), config["dataset"], entry, classes) for entry in entries]
        tables: dict[tuple[str, str, str], MatchTable] = {}
        scores: dict[tuple[str, str, str], dict[str, float]] = {}
        for (method, point), path in prediction_files.items():
            found = read_predictions(path, ids)
            images = [
                {**truth[i], "pred": [(mapping[n], s, b) for n, s, b in found[i] if n in mapping]}
                for i in range(len(entries))
            ]
            for subset, members in subsets.items():
                table = build_match_table([images[i] for i in members], classes)
                overall = score_table(table, with_f1=False)["overall"]
                label = f"{method}/{point}/{subset}"
                for metric in METRICS:
                    if abs(overall[metric] - recorded[label]["overall"][metric]) > SAME_SCORE:
                        raise ValueError(f"{label} 的 {metric} 重算結果和來源 run 不同")
                tables[(method, point, subset)] = table
                scores[(method, point, subset)] = overall
            print(f"{method}/{point} 重算和來源 run 一致", flush=True)

        for point in points:
            for subset, members in subsets.items():
                groups = [entries[i]["group"] for i in members]
                chosen = {method: tables[(method, point, subset)] for method in methods}
                samples = bootstrap_map(chosen, groups, draws=args.draws, seed=args.seed, workers=args.workers)
                # A draw without any box of some class averages over fewer classes.
                counts = chosen[methods[0]].gt_counts
                present = block_weights(groups, args.draws, args.seed) @ counts > 0
                incomplete = int((~present[:, counts.sum(axis=0) > 0].all(axis=1)).sum())
                run.log_metrics(
                    f"bootstrap/{point}/{subset}",
                    {"blocks": len(set(groups)), "draws": args.draws, "draws_missing_a_class": incomplete},
                )
                print(f"\n== {point} {subset}（{len(set(groups))} 個區塊，{incomplete} 次重抽缺某個類別）")
                for method in methods:
                    record = {}
                    for column, metric in enumerate(METRICS):
                        low, high = percentile_interval(samples[method][:, column], LEVEL)
                        record.update(
                            {metric: scores[(method, point, subset)][metric], f"{metric}_low": low, f"{metric}_high": high}
                        )
                    run.log_metrics(f"{method}/{point}/{subset}", record)
                    print(
                        f"{method:22s} mAP50-95 {record['map50_95']:.4f} "
                        f"[{record['map50_95_low']:.4f}, {record['map50_95_high']:.4f}]"
                    )
                for first, second in COMPARISONS:
                    if first not in methods or second not in methods:
                        continue
                    record = {}
                    for column, metric in enumerate(METRICS):
                        low, high = percentile_interval(samples[first][:, column] - samples[second][:, column], LEVEL)
                        difference = scores[(first, point, subset)][metric] - scores[(second, point, subset)][metric]
                        record.update(
                            {f"{metric}_diff": difference, f"{metric}_low": low, f"{metric}_high": high}
                        )
                    run.log_metrics(f"{first}-minus-{second}/{point}/{subset}", record)
                    print(
                        f"{first + ' − ' + second:22s} mAP50-95 {record['map50_95_diff']:+.4f} "
                        f"[{record['map50_95_low']:+.4f}, {record['map50_95_high']:+.4f}]  "
                        f"mAP50 {record['map50_diff']:+.4f} [{record['map50_low']:+.4f}, {record['map50_high']:+.4f}]"
                    )


if __name__ == "__main__":
    main()
