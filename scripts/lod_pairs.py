"""Use LOD's dark / normal train pairs to measure the real noise and tune the inverse ISP and the denoiser.

    uv run python scripts/lod_pairs.py conditions --data-root D:/datasets
    uv run python scripts/lod_pairs.py denoise --data-root D:/datasets --limit 100

``conditions`` reads every train pair with :mod:`rmvaes.pairs`: whether the
two frames agree, the dark frame's noise without the scene's texture (and what
a single-frame reading makes of it), the Bayer-domain slope that reproduces it,
the camera's white balance from its JPEG, and how well the inverse ISP turns
the JPEG back into the RAW frame. The run folder gets ``pairs.csv`` (one row per
pair) and ``conditions.csv`` in the format ``scripts/unprocess_sbu.py`` reads,
from the usable pairs only (neither file is committed). A usable pair whose JPEG
has too few grey blocks for the white balance borrows that of a random measured
pair (dark scenes fail more often, so dropping them would bias the brightness).

``denoise`` sweeps the guided filter's radius and ``eps`` on usable pairs,
with the normal frame as the reference (it has noise too, about a seventh of
the dark frame's, so every PSNR is a little low). The noise parameters are the
pipeline's (:func:`rmvaes.pipeline.estimate_noise_params`, the fast estimate);
each pair also gets the PSNR at the current setting with the full estimate,
for the comparison of #59. A frame without a reliable estimate stays noisy, as
in the pipeline. With ``bm3d`` installed
(``uv run --with bm3d``), BM3D in the same GAT domain gives an upper bound on
the first ``--bm3d`` pairs.

Only train pairs are read: test's normal frames must not be used for tuning.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from rmvaes import config, pairs
from rmvaes.datasets import manifest as lists
from rmvaes.datasets.layout import IMAGE_SETS, LOD_NORMAL
from rmvaes.denoise import denoise, gat, gat_inverse
from rmvaes.encoding import decode, encode
from rmvaes.experiment import start_run
from rmvaes.noise import estimate_image_noise
from rmvaes.noise_gpu import estimate_noise_batch
from rmvaes.paths import SPLITS_DIR
from rmvaes.pipeline import _denoise, estimate_noise_params
from rmvaes.unprocess import DEMOSAIC, Conditions, luminance_median, unprocess

CHANNELS = ("R", "G", "B")
QUANTILES = (5, 10, 25, 50, 75, 90, 99)
CONDITION_FIELDS = ("id", "wb_R", "wb_G", "wb_B", "brightness", "a", "b")
RADII = (1, 2, 3, 4, 6)
EPSS = (0.5, 1.0, 2.0, 4.0, 8.0)


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="用 LOD train 的暗圖／亮圖配對量真實雜訊，校正逆向 ISP 與降噪")
    parser.add_argument("command", choices=("conditions", "denoise"), help="conditions：量條件與雜訊；denoise：掃描降噪參數")
    parser.add_argument("--data-root", required=True, help="含 LOD/ 的資料夾")
    parser.add_argument("--name", default=None, help="run 名稱，預設 lod-pairs-<command>")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="模擬與降噪用的裝置")
    parser.add_argument("--workers", type=int, default=3, help="平行處理的行程數；每個 GPU 行程約用 1.8 GB")
    parser.add_argument("--limit", type=int, default=None, help="只處理前幾組配對（denoise 會均勻抽樣）")
    parser.add_argument("--bm3d", type=int, default=0, help="denoise：前幾組另外跑 BM3D 上限（需要 bm3d 套件，很慢）")
    return parser.parse_args()


def load_pair(data_root: Path, entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, Path]:
    """Read a train entry's dark frame, its normal frame and the path of the camera JPEG.

    Args:
        data_root: Folder holding ``LOD/``.
        entry: Split-list entry.

    Returns:
        dark: Decoded ``RAW_dark`` frame, float32.
        normal: Decoded ``RAW_normal`` frame, float32.
        jpeg: Path of the ``RGB_normal`` JPEG.

    Raises:
        FileNotFoundError: A frame is missing or not 16-bit.
    """
    raw_folder = IMAGE_SETS["lod-raw-dark"][0]
    dark_path = data_root / next(f for f in entry["files"] if f.startswith(f"{raw_folder}/"))
    normal = pairs.normal_id(entry["id"])
    frames = []
    for path in (dark_path, data_root / LOD_NORMAL["raw"] / f"{normal}.png"):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint16:
            raise FileNotFoundError(f"無法讀取 16-bit 影像：{path}")
        frames.append(decode(image[..., ::-1].astype(np.float64) / 65535).astype(np.float32))
    return frames[0], frames[1], data_root / LOD_NORMAL["jpeg"] / f"{normal}.JPG"


def read_jpeg(path: Path) -> np.ndarray:
    """RGB float image in ``[0, 1]``.

    Raises:
        FileNotFoundError: The file cannot be read.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"無法讀取 JPEG：{path}")
    return image[..., ::-1].astype(np.float64) / 255


def tone_check(normal: np.ndarray, jpeg: np.ndarray, wb: tuple[float, float, float]) -> dict[str, float]:
    """Unprocess the camera JPEG and compare its luminance quantiles with the RAW frame's.

    Both are cropped by a tenth on each side (the JPEG is lens-corrected), the
    brightness target is the RAW crop's median luminance, and there is no noise.

    Args:
        normal: Decoded ``RAW_normal`` frame.
        jpeg: Its camera JPEG, RGB in ``[0, 1]``.
        wb: Camera white balance from :func:`rmvaes.pairs.camera_white_balance`.

    Returns:
        deltas: ``smooth_q<p>`` and ``srgb_q<p>``, unprocessed minus RAW in
        encoded luminance, with and without the smoothstep curve; ``smooth_rg``
        and ``smooth_bg``, the mean channel ratios of the result over the RAW
        frame's.
    """
    height, width = normal.shape[:2]
    crop = (slice(height // 10, height - height // 10), slice(width // 10, width - width // 10))
    raw, picture = normal[crop].astype(np.float64), jpeg[crop]
    target = pairs.luminance_quantiles(raw, QUANTILES)
    linear = torch.from_numpy(raw).permute(2, 0, 1)[None]
    cond = [Conditions(wb=wb, brightness=float(luminance_median(linear).item()), a=0.01, b=0.0)]
    x = torch.from_numpy(np.ascontiguousarray(picture)).permute(2, 0, 1)[None].float()
    out: dict[str, float] = {}
    raw_mean = raw.reshape(-1, 3).mean(axis=0)
    for name, tone in (("smooth", True), ("srgb", False)):
        result = unprocess(x, cond, tone_curve=tone, noise=False)[0]
        out |= {f"{name}_q{q}": float(v) for q, v in zip(QUANTILES, pairs.luminance_quantiles(result, QUANTILES) - target)}
        if tone:
            mean = result.flatten(1).mean(dim=1).double().numpy()
            out["smooth_rg"] = float(mean[0] / mean[1] / (raw_mean[0] / raw_mean[1]))
            out["smooth_bg"] = float(mean[2] / mean[1] / (raw_mean[2] / raw_mean[1]))
    return out


def measure_pair(entry: dict[str, Any], data_root: Path, device: str) -> dict[str, Any]:
    """Everything ``conditions`` reads from one train pair.

    Args:
        entry: Split-list entry of the dark frame.
        data_root: Folder holding ``LOD/``.
        device: Torch device for the simulations.

    Returns:
        row: ``id``, the pair check, and for usable pairs the noise readings,
        the conditions and the tone check; ``error`` when something failed.
    """
    torch.set_num_threads(1)
    row: dict[str, Any] = {"id": entry["id"]}
    try:
        dark, normal, jpeg_path = load_pair(data_root, entry)
        check, valid = pairs.check_pair(dark, normal)
        row |= {"correlation": check.correlation, "green_ratio": check.green_ratio, "valid": check.valid, "usable": check.usable}
        if not check.usable:
            return row
        noise = pairs.pair_noise(dark, normal, valid)
        single = estimate_image_noise(dark)
        a = pairs.bayer_slope(normal, valid, noise[1].dark, device=device)
        ratio = pairs.simulated_noise_ratio(normal, valid, noise, a, device=device)
        jpeg = read_jpeg(jpeg_path)
        wb = pairs.camera_white_balance(normal, jpeg)
        for c, name in enumerate(CHANNELS):
            row |= {f"pair_a_{name}": noise[c].dark.a, f"pair_b_{name}": noise[c].dark.b,
                    f"single_a_{name}": single[c].a, f"sim_ratio_{name}": ratio[0, c], f"sim_ratio_upper_{name}": ratio[1, c]}
        row |= {"a": a, "brightness": float(luminance_median(torch.from_numpy(normal).permute(2, 0, 1)[None]).item())}
        if wb is None:
            return row | {"wb_measured": False}
        row |= {"wb_measured": True, "wb_R": wb[0], "wb_G": wb[1], "wb_B": wb[2]} | tone_check(normal, jpeg, wb)
    except (FileNotFoundError, ValueError) as exc:
        row["error"] = str(exc)
    return row


def quantiles(values: list[float] | np.ndarray, prefix: str) -> dict[str, float]:
    """p10 / p50 / p90 of the finite values, keyed ``<prefix>_p<q>``."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return {f"{prefix}_p{q}": float(np.percentile(v, q)) for q in (10, 50, 90)} if v.size else {}


def run_conditions(args: argparse.Namespace, entries: list[dict[str, Any]], split_list: Path) -> None:
    """Measure every train pair; write ``pairs.csv``, ``conditions.csv`` and the summary."""
    cfg = {
        "command": "conditions",
        "split": "train",
        "pairs": len(entries),
        "limit": args.limit,
        "check": {"min_correlation": pairs.MIN_CORRELATION, "green_ratio": list(pairs.GREEN_RATIO),
                  "min_valid": pairs.MIN_VALID, "motion_factor": pairs.MOTION_FACTOR},
        "white_balance": {"block": pairs.WB_BLOCK, "neutral": pairs.WB_NEUTRAL, "clipped": pairs.WB_CLIPPED,
                          "min_blocks": pairs.WB_MIN_BLOCKS, "missing": "borrowed from a random measured pair, seed 0"},
        "demosaic": DEMOSAIC,
        "downscale": config.LOD_DOWNSCALE,
        "noise": {"window": config.NOISE_WINDOW, "bins": config.NOISE_BINS, "clip_sigma": config.NOISE_CLIP_SIGMA},
    }
    with start_run(name=args.name or "lod-pairs-conditions", experiment="pairs", config=cfg, files={"split": split_list}) as run:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(partial(measure_pair, data_root=Path(args.data_root), device=args.device), entries, chunksize=4))
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with open(run.path / "pairs.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        good = [r for r in rows if r.get("usable") and "error" not in r]
        measured = [r for r in good if r["wb_measured"]]
        if not measured:
            raise RuntimeError("沒有任何配對量得到白平衡")
        # Dark frames fail the white balance more often; dropping them would bias the brightness, so they borrow one.
        rng = np.random.default_rng(0)
        for row in good:
            if not row["wb_measured"]:
                donor = measured[rng.integers(len(measured))]
                row |= {"wb_R": donor["wb_R"], "wb_G": donor["wb_G"], "wb_B": donor["wb_B"], "wb_from": donor["id"]}
        with open(run.path / "conditions.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CONDITION_FIELDS)
            writer.writeheader()
            writer.writerows({"id": r["id"], "wb_R": r["wb_R"], "wb_G": r["wb_G"], "wb_B": r["wb_B"],
                              "brightness": r["brightness"], "a": r["a"], "b": 0.0} for r in good)

        column = lambda key, subset=good: np.array([r[key] for r in subset], dtype=np.float64)  # noqa: E731
        overall: dict[str, float] = {
            "pairs": len(rows),
            "usable": sum(bool(r.get("usable")) for r in rows),
            "measured": len(good),
            "wb_measured": len(measured),
            "failed": sum("error" in r for r in rows),
        }
        for key in ("wb_R", "wb_B"):
            overall |= quantiles(column(key, measured), key)
        for key in ("brightness", "a"):
            overall |= quantiles(column(key), key)
        for name in CHANNELS:
            overall |= quantiles(column(f"pair_a_{name}"), f"pair_a_{name}")
            overall |= quantiles(column(f"single_a_{name}") / column(f"pair_a_{name}"), f"single_over_pair_{name}")
            overall |= quantiles(column(f"sim_ratio_{name}"), f"sim_ratio_{name}")
            overall |= quantiles(column(f"sim_ratio_upper_{name}"), f"sim_ratio_upper_{name}")
        for name in ("smooth", "srgb"):
            for q in QUANTILES:
                values = column(f"{name}_q{q}", measured)
                overall[f"{name}_q{q}_median"] = float(np.median(values))
                overall[f"{name}_q{q}_mean_abs"] = float(np.mean(np.abs(values)))
        overall |= quantiles(column("smooth_rg", measured), "smooth_rg") | quantiles(column("smooth_bg", measured), "smooth_bg")
        run.log_metrics("train-pairs", overall=overall)

        print(f"配對 {overall['pairs']} 組，可用 {overall['usable']} 組，量測完成 {overall['measured']} 組"
              f"（白平衡量到 {overall['wb_measured']} 組，其餘借用），失敗 {overall['failed']} 組")
        for name in CHANNELS:
            print(f"{name}：配對量到的 a 中位數 {overall[f'pair_a_{name}_p50']:.4g}，"
                  f"單張估計 ÷ 配對 中位數 {overall[f'single_over_pair_{name}_p50']:.2f}，"
                  f"模擬 ÷ 真實 雜訊 中位數 {overall[f'sim_ratio_{name}_p50']:.2f}"
                  f"（只看亮度高於中位數的部分 {overall[f'sim_ratio_upper_{name}_p50']:.2f}）")
        print("白平衡 R / B 中位數 {:.3f} / {:.3f}，Bayer a 中位數 {:.4g}，亮度中位數 {:.4g}".format(
            overall["wb_R_p50"], overall["wb_B_p50"], overall["a_p50"], overall["brightness_p50"]))
        print("色調曲線（逆向 JPEG − RAW，編碼亮度，中位數）smoothstep：" + "、".join(
            f"p{q} {overall[f'smooth_q{q}_median']:+.3f}" for q in QUANTILES))
        print("　　　　　　　　　　　　　　　　　　　只有 sRGB：" + "、".join(f"p{q} {overall[f'srgb_q{q}_median']:+.3f}" for q in QUANTILES))
        print(f"結果在 {run.path}")


def psnr(x: np.ndarray, reference: np.ndarray, valid: np.ndarray) -> float:
    """PSNR in LOD's encoded domain over the valid pixels."""
    mse = np.mean((encode(np.clip(x, 0, 1)) - encode(np.clip(reference, 0, 1)))[valid] ** 2)
    return float(10 * np.log10(1 / mse))


def sweep_pair(entry: dict[str, Any], bm3d: bool, data_root: Path, device: str) -> dict[str, Any]:
    """PSNR of every ``(radius, eps)`` on one pair, with the noise parameters the pipeline would use.

    Args:
        entry: Split-list entry of the dark frame.
        bm3d: Also run BM3D in the GAT domain.
        data_root: Folder holding ``LOD/``.
        device: Torch device.

    Returns:
        row: ``id``, ``noisy``, ``r<radius>_e<eps>`` and ``full`` PSNRs (and
        ``bm3d``), ``invalid`` / ``invalid_full`` when that estimate is not
        reliable, or ``skip`` / ``error``.
    """
    torch.set_num_threads(1)
    row: dict[str, Any] = {"id": entry["id"]}
    try:
        dark, normal, _ = load_pair(data_root, entry)
        check, valid = pairs.check_pair(dark, normal)
        if not check.usable:
            return row | {"skip": True}
    except (FileNotFoundError, ValueError) as exc:
        return row | {"error": str(exc)}
    x = torch.from_numpy(dark).permute(2, 0, 1)[None].to(device)
    noise = estimate_noise_params(x)
    full = estimate_noise_params(x, estimate_noise_batch)
    a, b, ok = noise.a, noise.b, bool(noise.valid[0])
    row |= {"invalid": not ok, "invalid_full": not bool(full.valid[0]), "noisy": psnr(dark, normal, valid)}
    for radius, eps in itertools.product(RADII, EPSS):
        out = denoise(x, a, b, radius=radius, eps=eps)[0].permute(1, 2, 0).cpu().numpy() if ok else dark
        row[f"r{radius}_e{eps:g}"] = psnr(out, normal, valid)
    row["full"] = psnr(_denoise(x, full)[0].permute(1, 2, 0).cpu().numpy(), normal, valid)
    for c, channel in enumerate(CHANNELS):
        row[f"a_{channel}"], row[f"a_full_{channel}"] = float(a[0, c]), float(full.a[0, c])
    if bm3d and ok:
        import bm3d as bm3d_module

        stable = gat(x, a, b)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
        result = torch.from_numpy(bm3d_module.bm3d_rgb(stable, sigma_psd=1.0)).permute(2, 0, 1)[None].float().to(device)
        row["bm3d"] = psnr(gat_inverse(result, a, b)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy(), normal, valid)
    return row


def run_denoise(args: argparse.Namespace, entries: list[dict[str, Any]], split_list: Path) -> None:
    """Sweep the denoiser on usable pairs; log the PSNR grid."""
    if args.limit is not None:
        entries = [entries[i] for i in np.linspace(0, len(entries) - 1, args.limit).round().astype(int)]
    cfg = {"command": "denoise", "split": "train", "pairs": len(entries), "limit": args.limit, "radii": list(RADII),
           "eps": list(EPSS), "bm3d": args.bm3d, "reference": "RAW_normal", "psnr_domain": "encoded",
           "current": {"radius": config.DENOISE_RADIUS, "eps": config.DENOISE_EPS},
           "estimate": {"pipeline": "estimate_noise_fast", "stride": config.NOISE_STRIDE, "compared": "estimate_noise_batch"}}
    with start_run(name=args.name or "lod-pairs-denoise", experiment="pairs", config=cfg, files={"split": split_list}) as run:
        flags = [i < args.bm3d for i in range(len(entries))]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(partial(sweep_pair, data_root=Path(args.data_root), device=args.device), entries, flags, chunksize=2))
        good = [r for r in rows if "noisy" in r]
        keys = ["noisy"] + [f"r{r}_e{e:g}" for r, e in itertools.product(RADII, EPSS)]
        current = f"r{config.DENOISE_RADIUS}_e{config.DENOISE_EPS:g}"
        overall: dict[str, float] = {"pairs": len(rows), "measured": len(good)}
        overall |= {f"psnr_{k}": float(np.mean([r[k] for r in good])) for k in keys}
        gain = np.array([r[current] - r["full"] for r in good])
        overall |= {
            "psnr_full": float(np.mean([r["full"] for r in good])),
            "fast_minus_full_mean": float(gain.mean()),
            "fast_minus_full_p5": float(np.percentile(gain, 5)),
            "fast_better_share": float(np.mean(gain > 0)),
            "invalid": float(sum(r["invalid"] for r in good)),
            "invalid_full": float(sum(r["invalid_full"] for r in good)),
        }
        for channel in CHANNELS:
            ratio = [r[f"a_{channel}"] / r[f"a_full_{channel}"] for r in good if not r["invalid"] and r[f"a_full_{channel}"] > 0]
            overall[f"a_fast_over_full_{channel}_median"] = float(np.median(ratio))
        with_bm3d = [r for r in good if "bm3d" in r]
        if with_bm3d:
            overall["bm3d_pairs"] = len(with_bm3d)
            overall["psnr_bm3d"] = float(np.mean([r["bm3d"] for r in with_bm3d]))
            overall["psnr_current_on_bm3d_pairs"] = float(np.mean([r[current] for r in with_bm3d]))
        run.log_metrics("train-pairs", overall=overall)
        with open(run.path / "sweep.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        best = max(keys[1:], key=lambda k: overall[f"psnr_{k}"])
        print(f"配對 {len(rows)} 組，量測 {len(good)} 組；未降噪 {overall['psnr_noisy']:.2f} dB，"
              f"最佳 {best} {overall[f'psnr_{best}']:.2f} dB")
        print(f"目前設定 {current}：便宜估計 {overall[f'psnr_{current}']:.2f} dB，完整估計 {overall['psnr_full']:.2f} dB，"
              f"差 {overall['fast_minus_full_mean']:+.3f} dB（{overall['fast_better_share']:.0%} 的配對較好）；"
              f"不可信而未降噪：便宜 {overall['invalid']:.0f} 張、完整 {overall['invalid_full']:.0f} 張")
        print("PSNR（列：半徑，欄：eps " + " ".join(f"{e:g}" for e in EPSS) + "）")
        for radius in RADII:
            print(f"  r={radius} " + " ".join(f"{overall[f'psnr_r{radius}_e{e:g}']:6.2f}" for e in EPSS))
        if with_bm3d:
            print(f"BM3D（{len(with_bm3d)} 組）{overall['psnr_bm3d']:.2f} dB，同樣配對上目前設定 {overall['psnr_current_on_bm3d_pairs']:.2f} dB")
        print(f"結果在 {run.path}")


def main() -> None:
    """Run the chosen command on LOD's train pairs."""
    args = parse_args()
    split_list = SPLITS_DIR / "lod.json"
    entries = lists.load(split_list)["splits"]["train"]
    if args.command == "conditions":
        run_conditions(args, entries[: args.limit], split_list)
    else:
        run_denoise(args, entries, split_list)


if __name__ == "__main__":
    main()
