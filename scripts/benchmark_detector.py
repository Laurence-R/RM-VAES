"""Latency of a #103 baseline from the ROD mosaic to detections, on this GPU (batch 1).

Exports ``train/weights/best.pt`` of a detector run to a static FP16 TensorRT engine at
1440 x 928 (beside the weights), then times each val frame in three stages with CUDA events:

* ``upload``: the 24-bit mosaic, held as ``int32`` in pinned memory, copied to the GPU;
* ``preprocess``: ``half_rgb`` (R, mean of the two greens, B) and the detector's fixed transform,
  in FP32, cast to FP16; the same arithmetic as :mod:`rmvaes.detector_input` without the
  square-root storage, which only exists for training from PNG;
* ``detector``: the engine's forward pass. YOLO26 is end to end, so there is no NMS.

Usage::

    PYTHONPATH=../ultralytics uv run python scripts/benchmark_detector.py \\
        --detector runs/2026-12-16-detector-rod-log --data-root E:/datasets
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from train_detector import fork_state

from rmvaes.datasets import manifest
from rmvaes.datasets.rod import RAW_HEIGHT, RAW_WIDTH, read_mosaic
from rmvaes.detector_input import FULL_SCALE, LOG_KNEE, TRANSFORMS, half_rgb_dn
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.paths import REPO_ROOT, SPLITS_DIR

STAGES = ("upload", "preprocess", "detector", "total")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="量 #103 基準偵測器從 ROD 馬賽克到偵測結果的延遲（batch 1）")
    parser.add_argument("--detector", required=True, type=Path, help="偵測器的 run 資料夾")
    parser.add_argument("--data-root", required=True, type=Path, help="資料集根目錄（含 ROD）")
    parser.add_argument("--frames", default=100, type=int, help="從 val 平均取幾張")
    parser.add_argument("--repeats", default=5, type=int, help="每張重複量幾次")
    parser.add_argument("--warmup", default=50, type=int, help="正式量測前的暖機次數")
    parser.add_argument("--name", default=None, help="run 名稱，預設 latency-<偵測器名稱>")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path)
    parser.add_argument("--fork", default=REPO_ROOT.parent / "ultralytics", type=Path,
                        help="ultralytics-hbd 的位置（PYTHONPATH 要先指向它）")
    return parser.parse_args()


def preprocess(mosaic: torch.Tensor, transform: str) -> torch.Tensor:
    """Detector input from a mosaic on the GPU.

    Args:
        mosaic: RGGB mosaic in DN, shape ``(H, W)``, any integer or float dtype.
        transform: One of :data:`rmvaes.detector_input.TRANSFORMS`.

    Returns:
        image: ``float16`` tensor of shape ``(1, 3, H / 2, W / 2)``, values in ``[0, 1]``.

    Raises:
        ValueError: ``transform`` is unknown.
    """
    m = mosaic.float()
    rgb = torch.stack([m[0::2, 0::2], (m[0::2, 1::2] + m[1::2, 0::2]) * 0.5, m[1::2, 1::2]])
    if transform == "linear":
        out = rgb / FULL_SCALE
    elif transform == "log":
        out = torch.log1p(rgb / LOG_KNEE) / math.log1p(FULL_SCALE / LOG_KNEE)
    else:
        raise ValueError(f"未知的輸入轉換：{transform}，可用的是 {TRANSFORMS}")
    return out.clamp(0.0, 1.0).half().unsqueeze(0)


def pick_frames(count: int) -> list[dict]:
    """Evenly spaced val entries, so day and night appear in their val proportions."""
    entries = manifest.load(SPLITS_DIR / "rod.json")["splits"]["val"]
    index = np.linspace(0, len(entries) - 1, min(count, len(entries))).round().astype(int)
    return [entries[i] for i in index]


def summary(times: list[float]) -> dict[str, float]:
    t = np.asarray(times)
    return {"p50_ms": float(np.percentile(t, 50)), "p99_ms": float(np.percentile(t, 99)), "mean_ms": float(t.mean())}


def main() -> None:
    """Export the engine, then time upload, preprocessing, and the engine over val frames."""
    args = parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "1")
    fork = fork_state(args.fork)
    from ultralytics import YOLO
    from ultralytics.nn.autobackend import AutoBackend

    detector = args.detector.resolve()
    weights = detector / "train" / "weights" / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"找不到偵測器權重：{weights}")
    trained = json.loads((detector / "config.json").read_text(encoding="utf-8"))
    transform = trained.get("input")
    if transform not in TRANSFORMS:
        raise ValueError(f"{detector.name} 不是 ROD 的基準偵測器（input = {transform}）")
    height, width = RAW_HEIGHT // 2, RAW_WIDTH // 2
    frames = pick_frames(args.frames)
    device = torch.device("cuda:0")
    cfg = {"detector": detector.name, "weights": str(weights), "input": transform, "imgsz": [height, width],
           "batch": 1, "precision": "fp16", "frames": len(frames), "repeats": args.repeats, "warmup": args.warmup,
           "gpu": torch.cuda.get_device_name(device), "ultralytics": fork}
    name = args.name or f"latency-{detector.name.split('detector-', 1)[-1]}"

    with start_run(name=name, experiment="detector-latency", config=cfg, runs_dir=args.runs_dir,
                   files={"weights": weights, "split": SPLITS_DIR / "rod.json"}) as run:
        engine = YOLO(str(weights)).export(format="engine", half=True, imgsz=(height, width), batch=1,
                                           device=0, dynamic=False)
        print(f"engine：{engine}")
        model = AutoBackend(engine, device=device, fp16=True)

        mosaics = []
        for entry in frames:
            raw = next(f for f in entry["files"] if f.endswith(".raw"))
            mosaics.append(torch.from_numpy(read_mosaic(args.data_root / raw).astype(np.int32)).pin_memory())

        reference = half_rgb_dn(mosaics[0].numpy().astype(np.uint32))
        check = preprocess(mosaics[0].to(device), "linear").float().squeeze(0).permute(1, 2, 0).cpu().numpy()
        error = np.abs(check * FULL_SCALE - reference).max() / FULL_SCALE
        if error > 1e-3:
            raise RuntimeError(f"GPU 的 half_rgb 和 rmvaes.detector_input.half_rgb_dn 不一致（最大差 {error:.2e}）")

        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        times = {stage: [] for stage in STAGES}
        for step in range(args.warmup + len(mosaics) * args.repeats):
            host = mosaics[step % len(mosaics)]
            events[0].record()
            mosaic = host.to(device, non_blocking=True)
            events[1].record()
            image = preprocess(mosaic, transform)
            events[2].record()
            model(image)
            events[3].record()
            torch.cuda.synchronize(device)
            if step < args.warmup:
                continue
            spans = [events[i].elapsed_time(events[i + 1]) for i in range(3)]
            for stage, span in zip(STAGES, [*spans, sum(spans)], strict=True):
                times[stage].append(span)

        result = {stage: summary(values) for stage, values in times.items()}
        run.log_metrics("val", overall={f"{stage}_{key}": value for stage, stats in result.items()
                                        for key, value in stats.items()})
        for stage, stats in result.items():
            print(f"{stage:10s} P50 {stats['p50_ms']:.2f} ms  P99 {stats['p99_ms']:.2f} ms  平均 {stats['mean_ms']:.2f} ms")


if __name__ == "__main__":
    main()
