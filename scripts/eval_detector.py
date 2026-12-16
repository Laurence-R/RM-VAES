"""Evaluate a trained HBD detector on val at a fixed operating point (#85).

    PYTHONPATH=../ultralytics uv run python scripts/eval_detector.py \\
        --detector runs/2026-12-10-detector-c1

The detector run comes from ``scripts/train_detector.py``; its ``best.pt`` and
``data.yaml`` are evaluated once more on ``val`` with ultralytics-hbd. mAP50 and
mAP50-95 are Ultralytics' own, from detections down to its validation default
confidence (0.001) so the precision-recall curve is complete. Precision,
recall, and F1 are read from the same validation's per-class confidence curves
at ``--conf`` (0.25, Ultralytics' prediction default), instead of the
confidence of best mean F1 that Ultralytics reports, which differs between
detectors. F1 is the harmonic mean of the class-mean precision and recall.

ROD detectors (#103) are validated with the input transform they were trained
with (``input`` in the detector run's config), on all val frames and, when the
dataset has them, on day and night frames separately (``val-day``,
``val-night``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from train_detector import fork_state, input_classes, subset_yamls

from rmvaes.eval.metrics import rates_at_confidence
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.paths import REPO_ROOT

DETECTOR_PREFIX = "detector-"


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="在 val 上以固定信心門檻評估 HBD 偵測器（#85）")
    parser.add_argument("--detector", required=True, type=Path, help="train_detector.py 的 run 資料夾")
    parser.add_argument("--conf", type=float, default=0.25, help="讀 P、R、F1 的信心門檻")
    parser.add_argument("--name", help="run 名稱；預設把偵測器 run 名稱的 detector- 換成 eval-，例如 eval-c1")
    parser.add_argument("--workers", type=int, default=1, help="DataLoader 的行程數")
    parser.add_argument("--fork", default=REPO_ROOT.parent / "ultralytics", type=Path,
                        help="ultralytics-hbd 的 repo（預設是 repo 旁邊的 ultralytics），必須已放在 PYTHONPATH 最前面")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層")
    return parser.parse_args()


def default_name(detector: Path) -> str:
    """Run name for evaluating one detector run.

    Args:
        detector: Detector run folder, e.g. ``runs/2026-12-10-detector-c1``.

    Returns:
        name: e.g. ``eval-c1``.

    Raises:
        ValueError: The folder name does not contain ``detector-``.
    """
    _, sep, suffix = detector.resolve().name.partition(DETECTOR_PREFIX)
    if not sep or not suffix:
        raise ValueError(f"無法從 {detector.name} 推出 run 名稱，請用 --name 指定")
    return f"eval-{suffix}"


def main() -> None:
    """Validate the detector's best weights and log mAP plus P, R, F1 at ``--conf``."""
    args = parse_args()
    fork = fork_state(args.fork)
    from ultralytics import YOLO

    detector = args.detector.resolve()
    weights = detector / "train" / "weights" / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"找不到偵測器權重：{weights}")
    trained = json.loads((detector / "config.json").read_text(encoding="utf-8"))
    data_yaml = Path(trained["train"]["data"])
    with open(data_yaml, encoding="utf-8") as handle:
        names = yaml.safe_load(handle)["names"]
    val_args = {"split": "val", "imgsz": trained["train"]["imgsz"], "batch": trained["train"]["batch"],
                "workers": args.workers}
    # Ultralytics keeps only imgsz, data, task and single_cls of a checkpoint's arguments, so the
    # padding the run trained with (0 for --pre, #119) must be passed again.
    if "pad_value" in trained["train"]:
        val_args["pad_value"] = trained["train"]["pad_value"]
    cfg = {"detector": detector.name, "weights": str(weights), "data": str(data_yaml), "conf": args.conf,
           "val": val_args, "ultralytics": fork}
    name = args.name or default_name(detector)

    scale = trained.get("detector_scale") or 1.0
    _, validator = input_classes(trained.get("input"), trained.get("pre"), scale)
    cfg.update(input=trained.get("input"), pre=trained.get("pre"), detector_scale=scale)

    with start_run(name=name, experiment="detector-eval", config=cfg, runs_dir=args.runs_dir,
                   files={"weights": weights, "data": data_yaml}) as run:
        for split, data_file in subset_yamls(data_yaml).items():
            metrics = YOLO(str(weights)).val(validator=validator, data=str(data_file), **val_args,
                                             project=str(run.path), name=split, exist_ok=True, plots=True)
            box = metrics.box
            rates = rates_at_confidence(box.px, box.p_curve, box.r_curve, args.conf)
            overall = {"map50": float(box.map50), "map50_95": float(box.map), "precision": rates["precision"],
                       "recall": rates["recall"], "f1": rates["f1"]}
            per_class = {}
            for i, c in enumerate(box.ap_class_index):
                precision, recall, f1 = rates["per_class"][i]
                per_class[names[int(c)]] = {"ap50": float(box.ap50[i]), "ap50_95": float(box.ap[i]),
                                            "precision": precision, "recall": recall, "f1": f1}
            run.log_metrics(split, overall=overall, per_class=per_class)
            print(f"{detector.name} {split}：mAP50 {overall['map50']:.4f}，mAP50-95 {overall['map50_95']:.4f}；"
                  f"信心 {args.conf}：P {overall['precision']:.4f}，R {overall['recall']:.4f}，F1 {overall['f1']:.4f}")
            if split == "val":
                checked = overall
        trained_metrics = detector / "metrics.json"
        if trained_metrics.is_file():
            before = json.loads(trained_metrics.read_text(encoding="utf-8")).get("val", {}).get("overall", {})
            for key in ("map50", "map50_95"):
                if key in before and abs(before[key] - checked[key]) > 1e-6:
                    print(f"注意：{key} 和訓練時記錄的 {before[key]:.6f} 不同")


if __name__ == "__main__":
    main()
