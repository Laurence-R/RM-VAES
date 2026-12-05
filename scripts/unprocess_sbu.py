"""Turn SBU-Shadow into LOD-like ``RAW_dark`` images for training the dark segmenter.

    uv run python scripts/unprocess_sbu.py --data-root D:/datasets \\
        --conditions runs/<date>-lod-conditions/conditions.csv --out D:/datasets/SBU-LOD

Every SBU image borrows the conditions (white balance, brightness, noise) of a
random LOD train frame and goes through ``rmvaes.unprocess.unprocess``. The
output folder gets, per split, ``images/<name>.png`` (16-bit, encoded like
``RAW_dark``), ``masks/<name>.png`` (shadow = 255, binarized at 128) and
``conditions.csv`` (which LOD frame each image borrowed). Nothing in it is
committed.

Afterwards the same statistics are computed on ``--compare`` synthetic images
and as many random LOD train frames, and logged under ``synthetic`` and
``lod-train`` in ``metrics.json``: encoded-luminance quantiles, channel ratios,
and the per-channel noise slope that ``rmvaes.noise`` measures in LOD's domain.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from rmvaes.datasets import manifest as lists
from rmvaes.datasets.layout import IMAGE_SETS, SBU_SPLITS
from rmvaes.encoding import decode, encode
from rmvaes.experiment import start_run
from rmvaes.noise import estimate_image_noise
from rmvaes.paths import SPLITS_DIR
from rmvaes.unprocess import DEMOSAIC, Conditions, to_uint16, unprocess

CHANNELS = ("R", "G", "B")
MASK_THRESHOLD = 128


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="把 SBU-Shadow 逆向成像 LOD RAW_dark 的 16-bit 影像")
    parser.add_argument("--data-root", required=True, help="含 SBU-shadow/ 與 LOD/ 的資料夾")
    parser.add_argument("--conditions", required=True, type=Path, help="scripts/lod_conditions.py 產生的 conditions.csv")
    parser.add_argument("--out", required=True, type=Path, help="輸出資料夾（不在 repo 裡）")
    parser.add_argument("--name", default="unprocess-sbu", help="run 名稱")
    parser.add_argument("--seed", type=int, default=0, help="抽條件與雜訊的 seed")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="運算裝置")
    parser.add_argument("--splits", nargs="+", default=list(SBU_SPLITS), choices=list(SBU_SPLITS), help="要產生的 split")
    parser.add_argument("--limit", type=int, default=None, help="每個 split 只處理前幾張（試跑用）")
    parser.add_argument("--compare", type=int, default=200, help="比較統計分布用的張數，0 表示不比較")
    parser.add_argument("--workers", type=int, default=8, help="比較統計時平行處理的行程數")
    return parser.parse_args()


def load_conditions(path: Path) -> list[tuple[str, Conditions]]:
    """Read ``conditions.csv``.

    Args:
        path: File written by ``scripts/lod_conditions.py``.

    Returns:
        conditions: ``(LOD id, conditions)`` per row, in file order.

    Raises:
        ValueError: The file has no rows.
    """
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"條件檔是空的：{path}")
    return [
        (row["id"], Conditions(wb=(float(row["wb_R"]), float(row["wb_G"]), float(row["wb_B"])),
                               brightness=float(row["brightness"]), a=float(row["a"]), b=float(row["b"])))
        for row in rows
    ]


def generate_split(
    split: str, data_root: Path, out: Path, conditions: list[tuple[str, Conditions]], seed: int, device: str, limit: int | None
) -> list[dict[str, Any]]:
    """Unprocess one SBU split.

    The LOD frame each image borrows comes from one generator per split, and
    each image's noise from its own generator seeded with ``(seed, split,
    index)``, so any image can be regenerated alone.

    Args:
        split: ``train`` or ``test``.
        data_root: Folder holding ``SBU-shadow/``.
        out: Output root.
        conditions: From :func:`load_conditions`.
        seed: Base seed.
        device: Torch device.
        limit: Process only this many images.

    Returns:
        rows: One record per image: name, borrowed LOD id and its conditions.

    Raises:
        FileNotFoundError: An image has no mask, or the split folder is empty.
    """
    folder = data_root / SBU_SPLITS[split]
    images = sorted((folder / "ShadowImages").glob("*.jpg"))[:limit]
    if not images:
        raise FileNotFoundError(f"找不到 SBU 影像：{folder / 'ShadowImages'}")
    split_index = list(SBU_SPLITS).index(split)
    picks = np.random.default_rng([seed, split_index]).integers(len(conditions), size=len(images))
    (out / split / "images").mkdir(parents=True, exist_ok=True)
    (out / split / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (image_path, pick) in enumerate(zip(images, picks)):
        mask_path = folder / "ShadowMasks" / f"{image_path.stem}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if mask is None or bgr is None:
            raise FileNotFoundError(f"讀不到影像或遮罩：{image_path}")
        lod_id, cond = conditions[pick]
        srgb = torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)[None].to(device).float() / 255
        generator = torch.Generator(device=device).manual_seed(seed * 1_000_000 + split_index * 100_000 + index)
        linear = unprocess(srgb, [cond], generator=generator)[0]
        cv2.imwrite(str(out / split / "images" / f"{image_path.stem}.png"), to_uint16(linear)[..., ::-1])
        cv2.imwrite(str(out / split / "masks" / f"{image_path.stem}.png"), np.where(mask >= MASK_THRESHOLD, 255, 0).astype(np.uint8))
        rows.append({"name": image_path.stem, "lod_id": lod_id, "wb_R": cond.wb[0], "wb_B": cond.wb[2],
                     "brightness": cond.brightness, "a": cond.a, "b": cond.b})
    with open(out / split / "conditions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def image_stats(path: Path) -> dict[str, Any]:
    """Statistics of one encoded 16-bit image, the same for LOD and synthetic files.

    Args:
        path: 16-bit PNG encoded like ``RAW_dark``.

    Returns:
        stats: ``lum``, a subsample of encoded Rec. 709 luminance; ``r_g`` and
        ``b_g``, mean channel ratios in linear terms; ``a_R``, ``a_G``, ``a_B``,
        the noise slopes of :func:`rmvaes.noise.estimate_image_noise`.
    """
    torch.set_num_threads(1)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64) / 65535
    linear = decode(image)
    lum = encode(linear @ np.array([0.2126, 0.7152, 0.0722]))
    mean = linear.reshape(-1, 3).mean(axis=0)
    stats: dict[str, Any] = {"lum": lum.ravel()[::97].astype(np.float32), "r_g": mean[0] / mean[1], "b_g": mean[2] / mean[1]}
    try:
        fits = estimate_image_noise(linear)
        stats |= {f"a_{c}": fit.a for c, fit in zip(CHANNELS, fits)}
    except ValueError:
        stats |= {f"a_{c}": float("nan") for c in CHANNELS}
    return stats


def summarize(stats: list[dict[str, Any]]) -> dict[str, float]:
    """Pool :func:`image_stats` over images.

    Args:
        stats: One entry per image.

    Returns:
        overall: Quantiles of pooled encoded luminance, medians of the channel
        ratios and noise slopes, and the slope ratios to green.
    """
    lum = np.concatenate([s["lum"] for s in stats])
    overall: dict[str, float] = {"images": len(stats)}
    overall |= {f"lum_p{q}": float(np.percentile(lum, q)) for q in (10, 50, 90, 99)}
    for key in ("r_g", "b_g", "a_R", "a_G", "a_B"):
        values = np.array([s[key] for s in stats], dtype=np.float64)
        values = values[np.isfinite(values)]
        overall |= {f"{key}_p10": float(np.percentile(values, 10)), f"{key}_p50": float(np.median(values)),
                    f"{key}_p90": float(np.percentile(values, 90))}
    a_g = np.array([s["a_G"] for s in stats])
    for c in ("R", "B"):
        ratio = np.array([s[f"a_{c}"] for s in stats]) / a_g
        overall[f"a_{c}_over_a_G_p50"] = float(np.nanmedian(ratio[a_g > 0]))
    return overall


def main() -> None:
    """Generate the splits, then compare their statistics with LOD train."""
    args = parse_args()
    data_root = Path(args.data_root)
    conditions = load_conditions(args.conditions)
    cfg = {
        "seed": args.seed,
        "splits": args.splits,
        "limit": args.limit,
        "conditions": len(conditions),
        "tone_curve": "inverse smoothstep",
        "demosaic": DEMOSAIC,
        "mask_threshold": MASK_THRESHOLD,
        "compare": args.compare,
    }
    with start_run(name=args.name, experiment="inverse-isp", config=cfg,
                   files={"conditions": args.conditions, "split": SPLITS_DIR / "lod.json"}) as run:
        for split in args.splits:
            rows = generate_split(split, data_root, args.out, conditions, args.seed, args.device, args.limit)
            run.log_metrics(f"sbu-{split}", overall={"images": len(rows), "distinct_lod_frames": len({r["lod_id"] for r in rows})})
            print(f"{split}：產生 {len(rows)} 張到 {args.out / split}")
        if args.compare <= 0:
            return
        rng = np.random.default_rng(args.seed)
        synthetic = sorted((args.out / args.splits[0] / "images").glob("*.png"))
        synthetic = [synthetic[i] for i in rng.choice(len(synthetic), size=min(args.compare, len(synthetic)), replace=False)]
        raw_folder = IMAGE_SETS["lod-raw-dark"][0]
        train = lists.load(SPLITS_DIR / "lod.json")["splits"]["train"]
        lod = [data_root / next(f for f in train[i]["files"] if f.startswith(f"{raw_folder}/"))
               for i in rng.choice(len(train), size=min(args.compare, len(train)), replace=False)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            synthetic_stats = list(pool.map(image_stats, synthetic, chunksize=4))
            lod_stats = list(pool.map(image_stats, lod, chunksize=4))
        for split, stats in (("synthetic", synthetic_stats), ("lod-train", lod_stats)):
            overall = summarize(stats)
            run.log_metrics(split, overall=overall)
            print(f"{split}：亮度（編碼）p10/p50/p90 {overall['lum_p10']:.3f}/{overall['lum_p50']:.3f}/{overall['lum_p90']:.3f}，"
                  f"R/G {overall['r_g_p50']:.3f}、B/G {overall['b_g_p50']:.3f}，"
                  f"a_G 中位數 {overall['a_G_p50']:.4f}，a_R/a_G {overall['a_R_over_a_G_p50']:.2f}、a_B/a_G {overall['a_B_over_a_G_p50']:.2f}")
        np.savez_compressed(run.path / "compare.npz", synthetic=np.concatenate([s["lum"] for s in synthetic_stats]),
                            lod=np.concatenate([s["lum"] for s in lod_stats]))


if __name__ == "__main__":
    main()
