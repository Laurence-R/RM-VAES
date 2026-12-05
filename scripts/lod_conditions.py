"""Measure the shooting conditions of every LOD train frame for the inverse ISP.

    uv run python scripts/lod_conditions.py --data-root D:/datasets

Each ``RAW_dark`` frame is decoded and measured with
``rmvaes.unprocess.measure_conditions``: grey-world white balance in camera
space, median luminance, and the Bayer-domain shot-noise slope ``a``,
calibrated by simulation at the sensor's resolution (a GPU is about ten
times faster: 1.5 s a frame on an RTX 5070 Laptop). The run folder gets
``conditions.csv`` with one row per frame (not committed;
``scripts/unprocess_sbu.py`` reads it), and ``metrics.json`` with the spread
of each quantity.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from rmvaes import config
from rmvaes.datasets import manifest as lists
from rmvaes.datasets.layout import IMAGE_SETS
from rmvaes.encoding import decode
from rmvaes.experiment import start_run
from rmvaes.paths import SPLITS_DIR
from rmvaes.unprocess import CALIBRATION_RADIUS, DEMOSAIC, SATURATED, measure_conditions

FIELDS = ("id", "wb_R", "wb_G", "wb_B", "brightness", "a", "b")


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="量測 LOD train 每張影像的拍攝條件（白平衡、亮度、雜訊），給逆向 ISP 用")
    parser.add_argument("--data-root", required=True, help="含 LOD/ 的資料夾")
    parser.add_argument("--name", default="lod-conditions", help="run 名稱")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="模擬用的裝置（GPU 快很多）")
    parser.add_argument("--workers", type=int, default=3, help="平行處理的行程數；每個 GPU 行程約用 1.8 GB")
    parser.add_argument("--limit", type=int, default=None, help="只處理前幾張（試跑用，不當正式成績）")
    return parser.parse_args()


def measure_file(path: Path, device: str = "cpu") -> dict[str, Any]:
    """Measure one ``RAW_dark`` PNG.

    Args:
        path: 16-bit PNG.
        device: Torch device for the calibration.

    Returns:
        row: ``wb_R`` … ``b``, or ``error`` when the frame could not be measured.
    """
    torch.set_num_threads(1)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16:
        return {"error": f"無法讀取 16-bit 影像：{path}"}
    linear = decode(image[..., ::-1].astype(np.float64) / 65535)
    try:
        cond = measure_conditions(linear, device=device)
    except ValueError as exc:
        return {"error": str(exc)}
    if cond is None:
        return {"error": "雜訊斜率 a ≤ 0 或沒有未飽和的像素"}
    return {"wb_R": cond.wb[0], "wb_G": cond.wb[1], "wb_B": cond.wb[2], "brightness": cond.brightness, "a": cond.a, "b": cond.b}


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Quantiles of each measured quantity over frames.

    Args:
        rows: Successful rows of :func:`measure_file`.

    Returns:
        overall: Frame count and the p10 / p50 / p90 of ``wb_R``, ``wb_B``,
        ``brightness`` and ``a``.
    """
    overall: dict[str, float] = {"frames": len(rows)}
    for key in ("wb_R", "wb_B", "brightness", "a"):
        values = np.array([row[key] for row in rows], dtype=np.float64)
        overall |= {f"{key}_p{q}": float(np.percentile(values, q)) for q in (10, 50, 90)}
    return overall


def main() -> None:
    """Measure every train frame, write the per-frame table and the summary."""
    args = parse_args()
    split_list = SPLITS_DIR / "lod.json"
    raw_folder = IMAGE_SETS["lod-raw-dark"][0]
    entries = lists.load(split_list)["splits"]["train"][: args.limit]
    paths = [
        Path(args.data_root) / next(f for f in entry["files"] if f.startswith(f"{raw_folder}/")) for entry in entries
    ]
    cfg = {
        "split": "train",
        "frames": len(paths),
        "downscale": config.LOD_DOWNSCALE,
        "limit": args.limit,
        "camera": "Canon EOS 5D Mark IV",
        "cam_xyz": list(config.LOD_CAM_XYZ),
        "saturated": SATURATED,
        "demosaic": DEMOSAIC,
        "calibration_radius": CALIBRATION_RADIUS,
        "denoise": {"radius": config.DENOISE_RADIUS, "eps": config.DENOISE_EPS},
        "noise": {"window": config.NOISE_WINDOW, "bins": config.NOISE_BINS, "clip_sigma": config.NOISE_CLIP_SIGMA},
    }
    with start_run(name=args.name, experiment="inverse-isp", config=cfg, files={"split": split_list}) as run:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(partial(measure_file, device=args.device), paths, chunksize=4))
        rows, failed = [], []
        for entry, result in zip(entries, results):
            (failed if "error" in result else rows).append({"id": entry["id"], **result})
        with open(run.path / "conditions.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        overall = summarize(rows)
        overall["failed"] = len(failed)
        run.log_metrics("train", overall=overall)
        for row in failed[:10]:
            print(f"{row['id']}: {row['error']}")
        print(f"完成 {len(rows)} 張，失敗 {len(failed)} 張；結果在 {run.path / 'conditions.csv'}")
        for key in ("wb_R", "wb_B", "brightness", "a"):
            print(f"{key}: p10 {overall[f'{key}_p10']:.4g}、中位數 {overall[f'{key}_p50']:.4g}、p90 {overall[f'{key}_p90']:.4g}")


if __name__ == "__main__":
    main()
