"""What are the sample values of ROD's RAW files (#101)?

    uv run python scripts/check_rod_raw.py --data-root E:/datasets

Samples frames of each condition from the fixed ROD list (train, val, and
test alike) and measures, on the 24-bit mosaic as :func:`rmvaes.datasets.rod.read_mosaic`
returns it:

- white level: how many frames reach :data:`~rmvaes.datasets.rod.WHITE_LEVEL`,
  and whether any sample is above it;
- black level: share of zeros per channel, and the count of 0 over the count
  of 1 (a noise tail cut at 0 gives a ratio well above 1; empty when fewer
  than 1000 samples are 1, as in most day frames);
- linearity across the HDR segments: in flat areas, each green of the red rows
  over the mean of its four diagonal greens of the blue rows, binned by level
  (from 300, bins with at least 5000 samples). A capture merged with the wrong
  scale would make the ratio jump at its boundary; a slow drift of about 1% is
  the usual imbalance between the two greens;
- code lattice: step between used codes between 250k and 480k, per channel.

The binned green ratios (``linearity.csv``) and a half-resolution render of a
few frames as RGGB and as BGGR (``bayer.jpg``) stay in the run folder.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from rmvaes.datasets import manifest, rod
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.paths import SPLITS_DIR

CHANNELS = ("R", "Gr", "Gb", "B")
LEVEL_EDGES = np.geomspace(100, 1.6e7, 33)
RATIO_FLOOR = 300
"""Below this level noise and the clip at 0 bias the flat-area selection."""
RATIO_MIN_COUNT = 5000
LATTICE_BAND = (250_000, 480_000)
RENDERS = 2


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="量測 ROD RAW 的數值特性：白階、黑階、跨 HDR 段的線性、碼值間距（#101）"
    )
    parser.add_argument("--data-root", required=True, type=Path, help="放 ROD/ 的資料根目錄")
    parser.add_argument("--frames", default=60, type=int, help="每種拍攝條件抽幾張")
    parser.add_argument("--seed", default=0, type=int, help="抽樣的亂數種子")
    parser.add_argument("--name", default="rod-raw", help="run 名稱")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層（試跑時可指到暫存資料夾）")
    return parser.parse_args()


def raw_paths(fixed: dict, condition: str) -> list[str]:
    """List the RAW files of one condition in the fixed list.

    Args:
        fixed: Loaded ``data/splits/rod.json``.
        condition: ``day`` or ``night``.

    Returns:
        paths: Relative RAW paths of every split.
    """
    return sorted(
        name
        for split in fixed["splits"].values()
        for entry in split
        if entry["condition"] == condition
        for name in entry["files"]
        if name.endswith(".raw")
    )


def lattice_step(values: np.ndarray, low: int, high: int) -> float | None:
    """Fit the spacing of the groups of used codes inside a band.

    Args:
        values: Samples of one channel.
        low: Lower end of the band.
        high: Upper end of the band.

    Returns:
        step: Least-squares spacing of group starts, or ``None`` when fewer
        than 200 groups fall in the band or neighbouring groups are too
        rarely one step apart (sparse frames skip groups).
    """
    used = np.unique(values[(values >= low) & (values < high)])
    starts = used[np.r_[True, np.diff(used) > 1]] if used.size else used
    if starts.size < 200:
        return None
    gaps = np.diff(starts)
    common = np.bincount(gaps)
    rough = int(common.argmax())
    # A step like 114.99 shows up as gaps of 114 and 115.
    if common[rough - 1 : rough + 2].sum() < 0.5 * gaps.size:
        return None
    index = np.round((starts - starts[0]) / rough)
    slope, _ = np.polyfit(index, starts.astype(np.float64), 1)
    return float(slope)


def green_ratios(mosaic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ratio of each red-row green to its four blue-row neighbours, in flat areas.

    Args:
        mosaic: Output of :func:`rmvaes.datasets.rod.decode_mosaic`.

    Returns:
        level: Mean of the four neighbours.
        ratio: Centre over that mean.
    """
    m = mosaic.astype(np.float64)
    gr, gb = m[0::2, 1::2], m[1::2, 0::2]
    centre = gr[1:-1, :-1]
    around = np.stack([gb[:-2, :-1], gb[:-2, 1:], gb[1:-1, :-1], gb[1:-1, 1:]])
    level = around.mean(0)
    white = max(rod.WHITE_LEVEL.values())
    keep = (
        (np.ptp(around, axis=0) < 0.1 * level) & (level > 0) & (centre < 0.95 * white) & (around.max(0) < 0.95 * white)
    )
    return level[keep], centre[keep] / level[keep]


def render(mosaic: np.ndarray, condition: str, stem: str) -> np.ndarray:
    """Half-resolution previews as RGGB and as BGGR, grey-world balanced.

    Args:
        mosaic: Output of :func:`rmvaes.datasets.rod.decode_mosaic`.
        condition: ``day`` or ``night``.
        stem: Frame name for the caption.

    Returns:
        tile: ``uint8`` BGR image with the two readings side by side.
    """
    r, g, b = rod.half_rgb(rod.pack_bayer(mosaic, condition)).astype(np.float64)
    tiles = []
    for name, rgb in (("RGGB", (r, g, b)), ("BGGR", (b, g, r))):
        img = np.stack(rgb, -1)
        img = img * (img[..., 1].mean() / img.reshape(-1, 3).mean(0))
        img = np.clip(img / np.percentile(img, 99.5), 0, 1) ** (1 / 2.2)
        bgr = cv2.resize((img[..., ::-1] * 255).astype(np.uint8), (720, 464), interpolation=cv2.INTER_AREA)
        cv2.putText(bgr, f"{stem} {name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(bgr)
    return np.hstack(tiles)


def main() -> None:
    """Measure the sampled frames and record one run."""
    args = parse_args()
    fixed_path = SPLITS_DIR / "rod.json"
    fixed = manifest.load(fixed_path)
    cfg = {"frames": args.frames, "seed": args.seed, "level_edges": LEVEL_EDGES.tolist(), "lattice_band": LATTICE_BAND}
    rng = np.random.default_rng(args.seed)
    with start_run(
        name=args.name, experiment="rod-raw", config=cfg, runs_dir=args.runs_dir, files={"split": fixed_path}
    ) as run:
        previews = []
        rows = []
        for condition in rod.CONDITIONS:
            paths = raw_paths(fixed, condition)
            picked = [paths[i] for i in sorted(rng.choice(len(paths), args.frames, replace=False))]
            white = rod.WHITE_LEVEL[condition]
            at_white = above_white = 0
            zeros = {c: [] for c in CHANNELS}
            first = np.zeros(2, np.int64)
            steps = {c: [] for c in CHANNELS}
            bins = [[] for _ in range(len(LEVEL_EDGES) - 1)]
            for number, name in enumerate(picked):
                mosaic = rod.read_mosaic(args.data_root / name)
                at_white += int(mosaic.max() == white)
                above_white += int(mosaic.max() > white)
                for k, c in enumerate(CHANNELS):
                    plane = mosaic[k // 2 :: 2, k % 2 :: 2]
                    zeros[c].append(float((plane == 0).mean()))
                    step = lattice_step(plane, *LATTICE_BAND)
                    if step is not None:
                        steps[c].append(step)
                first += np.bincount(np.minimum(mosaic.ravel(), 2), minlength=3)[:2]
                level, ratio = green_ratios(mosaic)
                where = np.digitize(level, LEVEL_EDGES) - 1
                for b in range(len(bins)):
                    bins[b].append(ratio[where == b])
                if number < RENDERS:
                    previews.append(render(mosaic, condition, Path(name).stem))
            medians = []
            for b, parts in enumerate(bins):
                ratio = np.concatenate(parts)
                median = float(np.median(ratio)) if ratio.size else float("nan")
                rows.append([condition, LEVEL_EDGES[b], LEVEL_EDGES[b + 1], ratio.size, median])
                medians.append(median if ratio.size >= RATIO_MIN_COUNT and LEVEL_EDGES[b] >= RATIO_FLOOR else None)
            kept = [m for m in medians if m is not None]
            jumps = [abs(b - a) for a, b in zip(medians, medians[1:]) if a is not None and b is not None]
            reach = max(LEVEL_EDGES[b + 1] for b, m in enumerate(medians) if m is not None)
            overall = {
                "frames": len(picked),
                "frames_at_white_level": at_white,
                "frames_above_white_level": above_white,
                "zero_over_one": float(first[0] / first[1]) if first[1] >= 1000 else None,
                "green_ratio_min": min(kept),
                "green_ratio_max": max(kept),
                "green_ratio_max_jump": max(jumps),
                "green_ratio_top_level": float(reach),
            }
            per_channel = {
                c: {
                    "zero_share_median": float(np.median(zeros[c])),
                    "zero_share_max": float(np.max(zeros[c])),
                    "lattice_step_250k": float(np.median(steps[c])) if steps[c] else None,
                    "lattice_frames": len(steps[c]),
                }
                for c in CHANNELS
            }
            run.log_metrics(condition, overall=overall, per_class=per_channel)
            print(
                f"{condition}：{len(picked)} 張，{at_white} 張到白階 {white}，{above_white} 張超過；"
                f"0 與 1 的個數比 {'—（1 太少）' if overall['zero_over_one'] is None else format(overall['zero_over_one'], '.2f')}"
            )
            print(
                f"  平坦處兩個 G 的比值（{RATIO_FLOOR} 到 {reach:,.0f}）：{min(kept):.4f}–{max(kept):.4f}，"
                f"相鄰亮度區間最大跳動 {max(jumps):.4f}"
            )
            for c in CHANNELS:
                s = per_channel[c]
                step = "—" if s["lattice_step_250k"] is None else f"{s['lattice_step_250k']:.2f}"
                print(
                    f"  {c}：0 的比例中位數 {s['zero_share_median']:.4f}、最大 {s['zero_share_max']:.4f}；"
                    f"250k–480k 的碼值間距 {step}（{s['lattice_frames']} 張）"
                )
        with run.file("linearity.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["condition", "low", "high", "count", "median_ratio"], *rows])
        cv2.imwrite(str(run.file("bayer.jpg")), np.vstack(previews))


if __name__ == "__main__":
    main()
