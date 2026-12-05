"""Estimate the Poisson-Gaussian noise of every LOD train image.

    uv run python scripts/estimate_noise.py --data-root D:/datasets

Each ``RAW_dark`` image is decoded to linear values (``rmvaes.encoding``) and
each channel gets its own ``(a, b)`` (``rmvaes.noise``). The run folder gets
``noise.csv`` with one row per image (not committed), and ``metrics.json``
with the spread of the parameters: overall numbers, and per channel under
``per_class``.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rmvaes import config
from rmvaes.datasets import manifest as lists
from rmvaes.datasets.layout import IMAGE_SETS
from rmvaes.encoding import decode, libraw_curve
from rmvaes.experiment import start_run
from rmvaes.noise import estimate_image_noise
from rmvaes.paths import SPLITS_DIR

CHANNELS = ("R", "G", "B")


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="估計 LOD train 影像的 Poisson-Gaussian 雜訊參數")
    parser.add_argument("--data-root", required=True, help="含 LOD/ 的資料夾")
    parser.add_argument("--name", default="noise-lod-train", help="run 名稱")
    parser.add_argument("--workers", type=int, default=8, help="平行處理的行程數")
    parser.add_argument("--limit", type=int, default=None, help="只處理前幾張（試跑用，不當正式成績）")
    return parser.parse_args()


def estimate_file(path: Path) -> dict[str, Any]:
    """Estimate one ``RAW_dark`` PNG.

    Args:
        path: 16-bit PNG.

    Returns:
        row: ``a_R``, ``b_R``, ``r2_R`` and so on, or ``error`` when the image
        could not be fitted.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16:
        return {"error": f"無法讀取 16-bit 影像：{path}"}
    linear = decode(image[..., ::-1].astype(np.float64) / 65535)
    try:
        fits = estimate_image_noise(linear)
    except ValueError as exc:
        return {"error": str(exc)}
    row: dict[str, Any] = {}
    for name, fit in zip(CHANNELS, fits):
        row |= {f"a_{name}": fit.a, f"b_{name}": fit.b, f"r2_{name}": fit.r2, f"error_{name}": fit.error, f"bins_{name}": int(fit.kept.sum())}
    return row


def summarize(rows: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, dict[str, float | None]]]:
    """Spread of the parameters over images.

    Args:
        rows: Successful rows of :func:`estimate_file`.

    Returns:
        overall: Image count, how far ``a`` spreads between images, and the
            channel ratios of ``a``.
        per_channel: For each channel, quantiles of ``a`` and ``b``, the median
            ``r2`` and relative fit error with the share of large errors, quantiles of the
            mean offset ``-b / a``, the count of fits with ``a <= 0``, and the
            median number of bins the line was fitted to.
    """

    def column(key: str) -> np.ndarray:
        return np.array([row[key] for row in rows], dtype=np.float64)

    per_channel: dict[str, dict[str, float | None]] = {}
    for name in CHANNELS:
        a, b, r2 = column(f"a_{name}"), column(f"b_{name}"), column(f"r2_{name}")
        stats = {f"a_p{q}": float(np.percentile(a, q)) for q in (10, 50, 90)}
        stats |= {f"b_p{q}": float(np.percentile(b, q)) for q in (10, 50, 90)}
        error = column(f"error_{name}")
        stats |= {"r2_median": float(np.median(r2)), "error_median": float(np.median(error))}
        stats |= {"error_above_0.1": float(np.mean(error > 0.1)), "error_above_0.2": float(np.mean(error > 0.2))}
        offset = -b[a > 0] / a[a > 0]
        stats |= {f"offset_p{q}": float(np.percentile(offset, q)) for q in (10, 50, 90)}
        stats |= {"a_not_positive": int(np.sum(a <= 0)), "bins_kept_median": float(np.median(column(f"bins_{name}")))}
        per_channel[name] = stats
    a_g = column("a_G")
    overall = {
        "images": len(rows),
        "a_G_p90_over_p10": float(np.percentile(a_g, 90) / np.percentile(a_g, 10)),
        "a_R_over_a_G_median": float(np.median(column("a_R")[a_g > 0] / a_g[a_g > 0])),
        "a_B_over_a_G_median": float(np.median(column("a_B")[a_g > 0] / a_g[a_g > 0])),
    }
    return overall, per_channel


def main() -> None:
    """Estimate every train image, write the per-image table and the summary."""
    args = parse_args()
    split_list = SPLITS_DIR / "lod.json"
    raw_folder = IMAGE_SETS["lod-raw-dark"][0]
    entries = lists.load(split_list)["splits"]["train"][: args.limit]
    paths = [
        Path(args.data_root) / next(f for f in entry["files"] if f.startswith(f"{raw_folder}/")) for entry in entries
    ]
    curve = libraw_curve()
    cfg = {
        "split": "train",
        "images": len(paths),
        "limit": args.limit,
        "curve": {"power": curve.power, "slope": curve.slope, "toe": curve.toe, "offset": curve.offset},
        "window": config.NOISE_WINDOW,
        "bins": config.NOISE_BINS,
        "clip_sigma": config.NOISE_CLIP_SIGMA,
        "min_count": config.NOISE_MIN_COUNT,
    }
    with start_run(name=args.name, experiment="noise-params", config=cfg, files={"split": split_list}) as run:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(estimate_file, paths, chunksize=8))
        rows, failed = [], []
        for entry, result in zip(entries, results):
            (failed if "error" in result else rows).append({"id": entry["id"], **result})
        fields = ["id", *(f"{k}_{c}" for c in CHANNELS for k in ("a", "b", "r2", "error", "bins"))]
        with open(run.path / "noise.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        overall, per_channel = summarize(rows)
        overall["failed"] = len(failed)
        run.log_metrics("train", overall=overall, per_class=per_channel)
        for row in failed[:10]:
            print(f"{row['id']}: {row['error']}")
        print(f"完成 {len(rows)} 張，失敗 {len(failed)} 張；結果在 {run.path}")
        for name, stats in per_channel.items():
            print(f"{name}: a 中位數 {stats['a_p50']:.3g}（p10 {stats['a_p10']:.3g}、p90 {stats['a_p90']:.3g}），"
                  f"相對誤差中位數 {stats['error_median']:.3f}（> 0.2 占 {stats['error_above_0.2']:.1%}），a ≤ 0 共 {stats['a_not_positive']} 張")


if __name__ == "__main__":
    main()
