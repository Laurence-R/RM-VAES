"""Train the HBD dark-region segmenter on the synthetic SBU-LOD dataset with ultralytics-hbd.

    PYTHONPATH=../ultralytics uv run python scripts/train_segmenter.py \\
        --data D:/datasets/SBU-LOD-seg/data.yaml

The project's own ``ultralytics`` (PyPI) reads 16-bit images as 8 bits, so
training runs on the ultralytics-hbd fork, put ahead of the installed package
with ``PYTHONPATH``; the script refuses to start otherwise, and records the
fork's commit. The dataset comes from ``scripts/make_segmentation_data.py``.

The recipe follows the old ``yolo26n-sem-dark.pt`` (YOLO26n semantic, from
the Cityscapes ``yolo26n-sem.pt``, AdamW, 640, batch 32, 120 epochs, patience
15) so the two compare, with the project's augmentation decision: geometric
only (horizontal flip, mosaic, scale, ±5° rotation), no HSV. The epoch is
chosen on ``val``; the chosen weights are then evaluated once on ``test``
(SBU test), logged as ``test`` with the mIoU and per-class IoU. Weights stay
in the run folder (not committed).

One DataLoader worker by default. On Windows every worker is a separate Python
process with its own copy of torch (about 2 GB committed each), and WDDM charges
GPU allocations to system commit too, so the trainer at batch 32 holds about
11 GB. Four workers plus the validation workers ran past the commit limit of a
15 GB laptop (error 1455), which surfaced as ``CUDNN_STATUS_EXECUTION_FAILED``.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import ultralytics
import yaml

from rmvaes.experiment import start_run
from rmvaes.paths import REPO_ROOT, WEIGHTS_DIR


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="用 ultralytics-hbd 在合成的 SBU-LOD 上訓練 HBD 暗區分割模型")
    parser.add_argument("--data", required=True, type=Path, help="scripts/make_segmentation_data.py 產生的 data.yaml")
    parser.add_argument("--model", default=str(WEIGHTS_DIR / "yolo26n-sem.pt"), help="起始權重")
    parser.add_argument("--fork", default=REPO_ROOT.parent / "ultralytics", type=Path,
                        help="ultralytics-hbd 的 repo（預設是 repo 旁邊的 ultralytics），必須已放在 PYTHONPATH 最前面")
    parser.add_argument("--name", default="segmenter-hbd", help="run 名稱")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1, help="DataLoader 的行程數；Windows 上每個約占 2 GB 認可記憶體")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def fork_state(fork: Path) -> dict[str, str | bool]:
    """Version and commit of the ultralytics package actually imported.

    Args:
        fork: Root of the ultralytics-hbd repository.

    Returns:
        state: ``version``, ``path``, ``commit``, ``dirty``.

    Raises:
        RuntimeError: ``ultralytics`` was not imported from ``fork``.
    """
    package = Path(ultralytics.__file__).resolve().parent
    if fork.resolve() not in package.parents:
        raise RuntimeError(
            f"載入的 ultralytics 不是 ultralytics-hbd：{package}。請先設定 PYTHONPATH={fork}，再執行這支腳本"
        )

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(fork), *args], capture_output=True, text=True, check=True).stdout.strip()

    return {"version": ultralytics.__version__, "path": str(fork), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def main() -> None:
    """Train, pick the epoch on val, evaluate on test."""
    args = parse_args()
    fork = fork_state(args.fork)
    from ultralytics import YOLO

    with open(args.data, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    train_args = {
        "data": str(args.data), "epochs": args.epochs, "patience": args.patience, "imgsz": args.imgsz,
        "batch": args.batch, "workers": args.workers, "seed": args.seed, "deterministic": True,
        "optimizer": "AdamW", "lr0": 0.001667, "pretrained": True,
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 5.0, "flipud": 0.0, "fliplr": 0.5,
        "mosaic": 1.0, "scale": 0.5, "translate": 0.1,
    }
    cfg = {"model": args.model, "ultralytics": fork, "train": train_args, "data": data}
    with start_run(name=args.name, experiment="segmenter", config=cfg,
                   files={"data": args.data, "init_weights": Path(args.model)}) as run:
        model = YOLO(args.model)
        model.train(**train_args, project=str(run.path), name="train", exist_ok=True, plots=True)
        best = run.path / "train" / "weights" / "best.pt"
        for split in ("val", "test"):
            metrics = YOLO(str(best)).val(data=str(args.data), split=split, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                                          project=str(run.path), name=f"eval-{split}", exist_ok=True, plots=True)
            iou = metrics.per_class_iou
            per_class = {name: {"iou": float(iou[i])} for i, name in data["names"].items()}
            run.log_metrics(split, overall={"miou": float(metrics.miou), "pixel_accuracy": float(metrics.pixel_accuracy)},
                            per_class=per_class)
            print(f"{split}：mIoU {metrics.miou:.4f}，Dark IoU {per_class['dark']['iou']:.4f}，"
                  f"Bright IoU {per_class['bright']['iou']:.4f}，像素準確率 {metrics.pixel_accuracy:.4f}")
        print(f"權重在 {best}")


if __name__ == "__main__":
    main()
