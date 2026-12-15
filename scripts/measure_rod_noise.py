"""Measure the noise of ROD night frames and check the existing estimator and GAT (#102).

    uv run python scripts/measure_rod_noise.py --data-root E:/datasets

Needs the thumbnail cache of ``scripts/index_datasets.py`` (``.cache/dataset-index/rod-train.npz``)
to find frames where the car stands still. Only frames of the ``train`` split
of ``data/splits/rod.json`` are used. Everything is on the Bayer planes
(:func:`rmvaes.datasets.rod.pack_bayer`), in raw units (DN).

1. Reference curve from runs of static frames: every pixel's variance over the
   run, after scaling each frame to the run's exposure. The median over the
   pixels of a brightness bin, divided by the median of chi-square, resists the
   few that move. Bins whose spread is far above chi-square's (moving lights)
   are dropped.
2. Reference ``(a, b)`` of single frames from static pairs: the MAD variance
   of the exposure-matched difference, bins from 50 to 2000 DN, weighted line.
3. Single-frame estimates against that reference: the pipeline's
   (:func:`rmvaes.noise.estimate_noise` with ``statistic="mad"``,
   ``stride=2``), the full one (``"clipped"``, stride 1), and a green residual
   (each Gr minus the mean of its four diagonal Gb, flatter half of each bin).
4. GAT: transform both frames of a pair with :func:`rmvaes.denoise.gat` and
   measure the variance of the difference by brightness (1 = stabilized), once
   with the pipeline's estimate and once with the reference.
5. Which segment a pixel is in: in the static runs, the noise of pixels at
   600-2400 DN split by the brightest pixel of their 2x2 cell, and the share
   of cells at or above :data:`SWITCH_LEVEL` in random night frames.
6. Spatial correlation of the noise, on the difference of static pairs (no
   texture): neighbours in the same channel, two apart, and across channels.

Day frames are not measured: almost all their pixels are above the first
segment (3,500 DN), and static day runs are short.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch

from rmvaes.datasets import manifest, rod
from rmvaes.denoise import gat
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.noise import estimate_noise, fit_line, mad_variance
from rmvaes.paths import REPO_ROOT, SPLITS_DIR

CONDITION = "night"
CACHE = REPO_ROOT / ".cache" / "dataset-index" / "rod-train.npz"
RAW_DIR = "ROD/00Train-raws/00Train"
CHANNELS = ("R", "Gr", "Gb", "B")
STATIC_THRESHOLD = 0.01
"""Median absolute log difference of two thumbnails below which a pair counts as static."""
MIN_RUN = 20
PAIR_BLOCK = 20
"""At most one pair per block of this many frame numbers, so the pairs come from different stops."""
LINE_EDGES = np.geomspace(50, 2000, 17)
CURVE_EDGES = np.geomspace(4, 1.6e7, 8 * 22 + 1)
BANDS = ((40, 100), (100, 300), (300, 1000), (1000, 2000), (2000, 3200), (3800, 8000), (8000, 20000))
GAT_BANDS = ((30, 100), (100, 300), (300, 1000), (1000, 3000), (4000, 20000))
MAX_SPREAD = 1.6
SWITCH_LEVEL = 2500
"""Brightest pixel of a 2x2 cell from which the cell's noise follows the second segment."""
CELL_FRAMES = 40
CORRELATION_PAIRS = 20
"""Largest inter-quartile range of a bin's pixel variances, relative to chi-square's, that is kept."""


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="量測 ROD 夜間的雜訊，檢查現有雜訊估計與 GAT 能否沿用（#102）")
    parser.add_argument("--data-root", required=True, type=Path, help="放 ROD/ 的資料根目錄")
    parser.add_argument("--pairs", default=60, type=int, help="用幾組靜止的相鄰影像")
    parser.add_argument("--runs", default=6, type=int, help="用幾段靜止的連續影像算參考曲線")
    parser.add_argument("--seed", default=0, type=int, help="抽樣的亂數種子")
    parser.add_argument("--name", default="rod-noise", help="run 名稱")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層（試跑時可指到暫存資料夾）")
    return parser.parse_args()


def static_frames(train: set[str]) -> tuple[list[int], list[tuple[int, int]]]:
    """Find static adjacent pairs and runs among the night frames of the train split.

    Args:
        train: Frame ids of the train split.

    Returns:
        pairs: First frame number of each static pair.
        runs: ``(first, length)`` of each run of static frames, longest first.

    Raises:
        FileNotFoundError: The thumbnail cache is missing.
    """
    if not CACHE.is_file():
        raise FileNotFoundError(f"找不到縮圖快取 {CACHE}，先執行 scripts/index_datasets.py")
    stored = np.load(CACHE)
    names = np.array([str(n) for n in stored["names"]])
    order = np.argsort(names)
    names = names[order]
    thumbs = np.log(np.maximum(stored["thumbnails"][order].astype(np.float64), 1))
    stems = [Path(n).stem for n in names]
    numbers = np.array([int(re.search(r"(\d{5})", s)[1]) for s in stems])
    usable = np.array([s.startswith(CONDITION) and s in train for s in stems])
    change = np.median(np.abs(thumbs[1:] - thumbs[:-1]).reshape(len(thumbs) - 1, -1), axis=1)
    calm = usable[:-1] & usable[1:] & (numbers[1:] == numbers[:-1] + 1) & (change < STATIC_THRESHOLD)
    pairs = [int(numbers[i]) for i in np.flatnonzero(calm)]
    runs, start = [], None
    for i, still in enumerate(np.r_[calm, False]):
        if still and start is None:
            start = i
        elif not still and start is not None:
            if i - start + 1 >= MIN_RUN:
                runs.append((int(numbers[start]), i - start + 1))
            start = None
    return pairs, sorted(runs, key=lambda r: -r[1])


def read(data_root: Path, number: int) -> np.ndarray:
    """Read one night frame as float64 DN.

    Args:
        data_root: Dataset root.
        number: Frame number.

    Returns:
        mosaic: Shape ``(1856, 2880)``.
    """
    return rod.read_mosaic(data_root / RAW_DIR / f"{rod.frame_stem(CONDITION, number)}.raw").astype(np.float64)


def plane(mosaic: np.ndarray, k: int) -> np.ndarray:
    """Channel ``k`` (R, Gr, Gb, B) of a mosaic."""
    return mosaic[k // 2 :: 2, k % 2 :: 2]


def run_curve(frames: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Per-pixel temporal variance of a static run, binned by brightness.

    Args:
        frames: Shape ``(n, 1856, 2880)``, DN.
        rng: For the chi-square reference.

    Returns:
        curves: Channel name to rows ``(mean, pixels, variance, spread)``; ``spread``
        is the bin's inter-quartile range of pixel variances over chi-square's.
        cells: Channel name to ``(below, above)``: median variance over mean of
        pixels at 600-2400 DN whose cell's brightest pixel is below or at least
        :data:`SWITCH_LEVEL` (NaN with fewer than 150 pixels).
    """
    n = len(frames)
    white = rod.WHITE_LEVEL[CONDITION]
    reference = np.median(frames, axis=0)
    lit = (reference > 300) & (reference < 1e5)
    frames = frames / np.array([np.median(f[lit] / reference[lit]) for f in frames])[:, None, None]
    chi = rng.chisquare(n - 1, 200_000) / (n - 1)
    chi_median = np.median(chi)
    chi_iqr = np.subtract(*np.quantile(chi, [0.75, 0.25]))
    means = frames.mean(0)
    variances = frames.var(0, ddof=1)
    brightest = np.max(np.stack([plane(means, k) for k in range(4)]), axis=0)
    unclipped = (frames > 0).all(0) & (frames < 0.98 * white).all(0)
    cells = {}
    for k, name in enumerate(CHANNELS):
        m, v, ok = plane(means, k), plane(variances, k), plane(unclipped, k)
        own = ok & (m >= 600) & (m < 2400)
        split = []
        for side in (brightest < SWITCH_LEVEL, brightest >= SWITCH_LEVEL):
            t = own & side
            split.append(float(np.median(v[t] / m[t]) / chi_median) if t.sum() >= 150 else float("nan"))
        cells[name] = tuple(split)
    curves = {}
    for k, name in enumerate(CHANNELS):
        x = frames[:, k // 2 :: 2, k % 2 :: 2]
        good = (x > 0).all(0) & (x < 0.98 * white).all(0)
        mean = x.mean(0)[good]
        variance = x.var(0, ddof=1)[good]
        where = np.digitize(mean, CURVE_EDGES) - 1
        rows = []
        for b in range(len(CURVE_EDGES) - 1):
            inside = where == b
            if inside.sum() >= 200:
                v = variance[inside]
                level = np.median(v) / chi_median
                spread = np.subtract(*np.quantile(v, [0.75, 0.25])) / level / chi_iqr
                rows.append((mean[inside].mean(), inside.sum(), level, spread))
        curves[name] = np.array(rows)
    return curves, cells


def pair_line(x1: np.ndarray, x2: np.ndarray) -> tuple[float, float, float]:
    """Reference ``(a, b)`` of one channel from a static pair.

    Args:
        x1: Channel of the first frame, DN.
        x2: Same channel of the next frame.

    Returns:
        a: Slope.
        b: Intercept.
        ratio: Exposure of the first frame over the second.
    """
    ok = (x1 > 0) & (x2 > 0)
    lit = ok & (x1 > 300) & (x2 > 300)
    ratio = float(np.median(x1[lit] / x2[lit])) if lit.sum() > 500 else 1.0
    difference = (x1 - ratio * x2) / np.sqrt(1 + ratio**2)
    mean = (x1 + x2) / 2
    rows = []
    for low, high in zip(LINE_EDGES[:-1], LINE_EDGES[1:]):
        inside = ok & (mean >= low) & (mean < high)
        if inside.sum() > 3000:
            rows.append((mean[inside].mean(), mad_variance(difference[inside]), inside.sum()))
    if len(rows) < 4:
        return float("nan"), float("nan"), ratio
    m, v, n = np.array(rows).T
    a, b = np.polyfit(m, v, 1, w=np.sqrt(n) / v)
    return float(a), float(b), ratio


def green_estimate(mosaic: np.ndarray) -> tuple[float, float]:
    """Single-frame ``(a, b)`` from the greens: each Gr minus the mean of its four diagonal Gb.

    The two greens see nearly the same light, so the residual holds little
    texture; its noise variance is 1.25 times a pixel's. In each bin only the
    half with the smallest spread of the four neighbours is kept.

    Args:
        mosaic: One frame, DN.

    Returns:
        a: Slope.
        b: Intercept.
    """
    white = rod.WHITE_LEVEL[CONDITION]
    gr, gb = plane(mosaic, 1), plane(mosaic, 2)
    centre = gr[1:-1, :-1]
    around = np.stack([gb[:-2, :-1], gb[:-2, 1:], gb[1:-1, :-1], gb[1:-1, 1:]])
    ok = (centre > 0) & (around.min(0) > 0) & (centre < white) & (around.max(0) < white)
    mean = (centre + around.mean(0)) / 2
    residual = centre - around.mean(0)
    spread = np.ptp(around, axis=0)
    rows = []
    for low, high in zip(LINE_EDGES[:-1], LINE_EDGES[1:]):
        inside = ok & (mean >= low) & (mean < high)
        if inside.sum() > 2000:
            flat = inside & (spread <= np.median(spread[inside]))
            rows.append((mean[flat].mean(), mad_variance(residual[flat]) / 1.25, flat.sum()))
    m, v, n = np.array(rows).T
    a, b, _, _ = fit_line(m, v, n)
    return a, b


def gat_variances(x1: np.ndarray, x2: np.ndarray, ratio: float, a: float, b: float) -> list[float]:
    """Variance of the GAT difference of a static pair, by brightness band.

    Args:
        x1: Channel of the first frame, DN.
        x2: Same channel of the next frame.
        ratio: Exposure of the first frame over the second.
        a: Noise slope used by the transform, DN.
        b: Noise intercept, DN squared.

    Returns:
        variances: One per :data:`GAT_BANDS` (NaN when too few pixels or ``a <= 0``).
    """
    if not (np.isfinite(a) and a > 0):
        return [float("nan")] * len(GAT_BANDS)
    white = rod.WHITE_LEVEL[CONDITION]
    a_n, b_n = torch.tensor([[a / white]]), torch.tensor([[b / white**2]])
    z1 = gat(torch.from_numpy(x1 / white)[None, None], a_n, b_n)[0, 0].numpy()
    z2 = gat(torch.from_numpy(ratio * x2 / white)[None, None], a_n, b_n)[0, 0].numpy()
    difference = (z1 - z2) / np.sqrt(2)
    mean = (x1 + x2) / 2
    ok = (x1 > 0) & (x2 > 0) & (x1 < white) & (x2 < white)
    out = []
    for low, high in GAT_BANDS:
        inside = ok & (mean >= low) & (mean < high)
        out.append(mad_variance(difference[inside]) if inside.sum() > 2000 else float("nan"))
    return out


def bright_cell_share(data_root: Path, ids: list[str], rng: np.random.Generator) -> np.ndarray:
    """Share of 2x2 cells whose brightest pixel is at least :data:`SWITCH_LEVEL`.

    Args:
        data_root: Dataset root.
        ids: Night frame ids to sample from.
        rng: Sampler.

    Returns:
        shares: One per sampled frame.
    """
    shares = []
    for i in rng.choice(len(ids), min(CELL_FRAMES, len(ids)), replace=False):
        mosaic = rod.read_mosaic(data_root / RAW_DIR / f"{ids[i]}.raw")
        brightest = np.max(np.stack([plane(mosaic, k) for k in range(4)]), axis=0)
        shares.append(float((brightest >= SWITCH_LEVEL).mean()))
    return np.array(shares)


def noise_correlation(f1: np.ndarray, f2: np.ndarray) -> dict[str, float]:
    """Spatial correlation of the noise in the difference of a static pair.

    The difference is scaled by the square root of the level, and pixels far
    outside the expected noise (motion) are dropped. Only 50-2000 DN.

    Args:
        f1: First frame, DN.
        f2: Next frame.

    Returns:
        correlations: ``same_1`` (neighbours in the same channel, horizontal
        and vertical averaged over channels), ``same_diagonal``, ``same_2`` (two
        apart), ``cross`` (R with Gr of the same cell).
    """
    lit = (f1 > 300) & (f2 > 300)
    ratio = np.median(f1[lit] / f2[lit])
    mean = (f1 + f2) / 2
    z = (f1 - ratio * f2) / np.sqrt(2 * np.maximum(mean, 1))
    z = np.where((mean > 50) & (mean < 2000) & (np.abs(z) < 4 * np.sqrt(5)), z, np.nan)

    def corr(x: np.ndarray, y: np.ndarray) -> float:
        keep = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[keep], y[keep])[0, 1])

    planes = [plane(z, k) for k in range(4)]
    return {
        "same_1": float(np.mean([(corr(p[:, :-1], p[:, 1:]) + corr(p[:-1], p[1:])) / 2 for p in planes])),
        "same_diagonal": float(np.mean([corr(p[:-1, :-1], p[1:, 1:]) for p in planes])),
        "same_2": float(np.mean([(corr(p[:, :-2], p[:, 2:]) + corr(p[:-2], p[2:])) / 2 for p in planes])),
        "cross": corr(planes[0], planes[1]),
    }


def band_medians(curves: list[dict[str, np.ndarray]], name: str) -> list[float | None]:
    """Median of variance over mean per band, over runs, for one channel (or all)."""
    out = []
    for low, high in BANDS:
        values = []
        for curve in curves:
            for channel, rows in curve.items():
                if name in ("all", channel) and rows.size:
                    keep = (rows[:, 0] >= low) & (rows[:, 0] < high) & (rows[:, 3] < MAX_SPREAD)
                    values += list(rows[keep, 2] / rows[keep, 0])
        out.append(float(np.median(values)) if values else None)
    return out


def summary(values: np.ndarray) -> dict[str, float]:
    """Median, 10th and 90th percentile of the finite values."""
    v = values[np.isfinite(values)]
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def main() -> None:
    """Measure, compare, and record one run."""
    args = parse_args()
    fixed_path = SPLITS_DIR / "rod.json"
    fixed = manifest.load(fixed_path)
    train = {entry["id"] for entry in fixed["splits"]["train"]}
    pairs, runs = static_frames(train)
    rng = np.random.default_rng(args.seed)
    blocks: dict[int, int] = {}
    for first in rng.permutation(pairs):
        blocks.setdefault(int(first) // PAIR_BLOCK, int(first))
    chosen = sorted(blocks.values())
    chosen = sorted(rng.choice(chosen, min(args.pairs, len(chosen)), replace=False).tolist())
    runs = runs[: args.runs]
    cfg = {
        "condition": CONDITION,
        "static_threshold": STATIC_THRESHOLD,
        "pair_block": PAIR_BLOCK,
        "pairs": chosen,
        "runs": runs,
        "line_edges": LINE_EDGES.tolist(),
        "bands": BANDS,
        "gat_bands": GAT_BANDS,
        "max_spread": MAX_SPREAD,
        "seed": args.seed,
    }
    with start_run(
        name=args.name, experiment="rod-noise", config=cfg, runs_dir=args.runs_dir, files={"split": fixed_path}
    ) as run:
        print(f"靜止的相鄰影像 {len(pairs)} 組，取 {len(chosen)} 組；連續靜止 {MIN_RUN} 張以上的有 {len(runs)} 段")
        curves, cell_noise = [], []
        with run.file("curve.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow(["run", "channel", "mean", "pixels", "variance", "spread"])
            for first, length in runs:
                frames = np.stack([read(args.data_root, first + i) for i in range(length)])
                curve, cells = run_curve(frames, rng)
                curves.append(curve)
                cell_noise.append(cells)
                for channel, rows in curve.items():
                    out.writerows([[f"{first}x{length}", channel, *row] for row in rows])
        per_channel = {}
        for name in (*CHANNELS, "all"):
            values = band_medians(curves, name)
            per_channel[name] = {f"var_over_mean_{low}_{high}": v for (low, high), v in zip(BANDS, values)}
        run.log_metrics("curve", overall=per_channel.pop("all"), per_class=per_channel)

        night_train = sorted(i for i in train if i.startswith(CONDITION))
        shares = bright_cell_share(args.data_root, night_train, rng)
        cell_overall = {f"bright_cell_share_{k}": v for k, v in summary(shares).items()}
        cell_overall["bright_cell_share_max"] = float(shares.max())
        cell_channels = {}
        for name in CHANNELS:
            below = np.array([c[name][0] for c in cell_noise])
            above = np.array([c[name][1] for c in cell_noise])
            cell_channels[name] = {
                "var_over_mean_dark_cell": float(np.nanmedian(below)) if np.isfinite(below).any() else None,
                "var_over_mean_bright_cell": float(np.nanmedian(above)) if np.isfinite(above).any() else None,
            }
        run.log_metrics("cells", overall=cell_overall, per_class=cell_channels)

        correlations = []
        rows = []
        for number, first in enumerate(chosen):
            f1, f2 = read(args.data_root, first), read(args.data_root, first + 1)
            if number < CORRELATION_PAIRS:
                correlations.append(noise_correlation(f1, f2))
            ga, gb = green_estimate(f1)
            for k, name in enumerate(CHANNELS):
                x1, x2 = plane(f1, k), plane(f2, k)
                a_ref, b_ref, ratio = pair_line(x1, x2)
                normalized = x1 / rod.WHITE_LEVEL[CONDITION]
                estimates = []
                for statistic, stride in (("mad", 2), ("clipped", 1)):
                    try:
                        fit = estimate_noise(normalized, statistic=statistic, stride=stride)
                        white = rod.WHITE_LEVEL[CONDITION]
                        estimates += [fit.a * white, fit.b * white**2]
                    except ValueError:
                        estimates += [float("nan"), float("nan")]
                stabilized = gat_variances(x1, x2, ratio, estimates[0], estimates[1])
                stabilized += gat_variances(x1, x2, ratio, a_ref, b_ref)
                rows.append([first, name, a_ref, b_ref, *estimates, ga, gb, *stabilized])
        table = np.array([row[2:] for row in rows], dtype=np.float64)
        with run.file("pairs.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            head = [
                "first",
                "channel",
                "a_ref",
                "b_ref",
                "a_pipeline",
                "b_pipeline",
                "a_full",
                "b_full",
                "a_green",
                "b_green",
            ]
            head += [f"gat_pipeline_{lo}_{hi}" for lo, hi in GAT_BANDS] + [f"gat_ref_{lo}_{hi}" for lo, hi in GAT_BANDS]
            out.writerow(head)
            out.writerows(rows)
        a_ref = table[:, 0]
        overall = {f"a_ref_{k}": v for k, v in summary(a_ref).items()}
        overall |= {f"b_ref_{k}": v for k, v in summary(table[:, 1]).items()}
        for column, label in ((2, "pipeline"), (4, "full"), (6, "green")):
            overall |= {f"{label}_over_ref_{k}": v for k, v in summary(table[:, column] / a_ref).items()}
        for j, (low, high) in enumerate(GAT_BANDS):
            overall[f"gat_pipeline_{low}_{high}"] = summary(table[:, 8 + j])["median"]
            overall[f"gat_ref_{low}_{high}"] = summary(table[:, 8 + len(GAT_BANDS) + j])["median"]
        channels = {
            name: {
                "a_ref": summary(table[i::4, 0])["median"],
                "pipeline_over_ref": summary(table[i::4, 2] / table[i::4, 0])["median"],
                "full_over_ref": summary(table[i::4, 4] / table[i::4, 0])["median"],
            }
            for i, name in enumerate(CHANNELS)
        }
        run.log_metrics("pairs", overall=overall, per_class=channels)
        correlation = {key: float(np.median([c[key] for c in correlations])) for key in correlations[0]}
        run.log_metrics("correlation", overall=correlation)

        print("參考曲線（各段 var ÷ 亮度的中位數，所有通道）：")
        for (low, high), value in zip(BANDS, band_medians(curves, "all")):
            print(f"  {low:>6}–{high:<6} {'—' if value is None else f'{value:.2f}'}")
        print(
            f"靜止相鄰影像的參考 a（DN）：{overall['a_ref_median']:.2f}（p10 {overall['a_ref_p10']:.2f}、"
            f"p90 {overall['a_ref_p90']:.2f}），b 中位數 {overall['b_ref_median']:.1f}"
        )
        for label, text in (("pipeline", "管線的便宜估計"), ("full", "完整估計"), ("green", "綠色殘差")):
            print(
                f"  {text} ÷ 參考：{overall[f'{label}_over_ref_median']:.3f}（p10 {overall[f'{label}_over_ref_p10']:.3f}、"
                f"p90 {overall[f'{label}_over_ref_p90']:.3f}）"
            )
        print(
            f"2×2 格最亮的像素 ≥ {SWITCH_LEVEL} 的比例：中位數 {cell_overall['bright_cell_share_median']:.3f}、"
            f"p90 {cell_overall['bright_cell_share_p90']:.3f}、最大 {cell_overall['bright_cell_share_max']:.3f}"
        )
        for name, values in cell_channels.items():
            dark, bright = values["var_over_mean_dark_cell"], values["var_over_mean_bright_cell"]
            print(
                f"  {name}（本身 600–2400）：暗格 {dark if dark is None else round(dark, 2)}、亮格 {bright if bright is None else round(bright, 2)}"
            )
        print("雜訊的空間相關（靜止相鄰影像的差）：" + "、".join(f"{k} {v:+.3f}" for k, v in correlation.items()))
        print("GAT 後的變異數（1 = 穩定），管線估計／參考：")
        for low, high in GAT_BANDS:
            print(
                f"  {low:>6}–{high:<6} {overall[f'gat_pipeline_{low}_{high}']:.3f} / {overall[f'gat_ref_{low}_{high}']:.3f}"
            )


if __name__ == "__main__":
    main()
