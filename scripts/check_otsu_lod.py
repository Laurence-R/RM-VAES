"""How close is an Otsu luminance threshold to the HBD dark segmenter on LOD (#58)?

    uv run python scripts/check_otsu_lod.py --data-root D:/datasets

The professor's question was whether the segmenter does more than a threshold.
LOD has no dark-region labels, so this compares the two weights the pipeline
would fuse with, frame by frame on the fixed LOD list, both computed from the
same denoised frame as in :func:`rmvaes.pipeline.process_batch`:

- dark share: fraction of the frame with ``W > 0.5``, for each source;
- IoU of the two dark regions (``W > 0.5``), with an empty union counted as 1;
- mean absolute difference of the two weights;
- the Otsu threshold, as encoded luminance.

Whether either one helps the detector is the ablation's question, not this
script's. Overlays of a fixed sample stay in the run folder (not committed):
input, ``W`` of the segmenter, ``W`` of Otsu, and both fused outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from rmvaes.clahe import luminance
from rmvaes.config import OTSU_BINS
from rmvaes.datasets import manifest
from rmvaes.datasets.layout import IMAGE_SETS
from rmvaes.encoding import decode_tensor, encode_tensor
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.io import load_hdr_image
from rmvaes.paths import SEGMENTER_WEIGHTS, SPLITS_DIR
from rmvaes.pipeline import _denoise_stage, process_batch
from rmvaes.segmenter import extract_dark_weights, load_segmenter
from rmvaes.threshold import otsu_weights

OVERLAYS = 12


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="在 LOD 上比較 Otsu 亮度門檻與 HBD 暗區分割模型的暗區權重（#58）")
    parser.add_argument("--data-root", required=True, type=Path, help="放 LOD/ 的資料根目錄")
    parser.add_argument("--weights", default=SEGMENTER_WEIGHTS, type=Path, help="HBD 暗區分割模型")
    parser.add_argument("--split", default="val", choices=("train", "val"), help="LOD 清單的哪個 split")
    parser.add_argument("--name", default="otsu-lod", help="run 名稱")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層（試跑時可指到暫存資料夾）")
    return parser.parse_args()


def otsu_threshold(denoised: torch.Tensor, weight: torch.Tensor) -> float:
    """The encoded luminance at which an Otsu weight switches, read back from the weight.

    Args:
        denoised: Linear RGB, shape ``(1, 3, H, W)``.
        weight: Otsu weight of that frame, shape ``(1, 1, H, W)``.

    Returns:
        threshold: Lowest encoded luminance among the pixels Otsu calls bright,
        or ``1.0`` when the whole frame is dark.
    """
    lum = encode_tensor(luminance(denoised).clamp(0, 1))
    bright = lum[weight == 0]
    return float(bright.min()) if bright.numel() else 1.0


def to_bgr(image: torch.Tensor) -> np.ndarray:
    """uint8 BGR view of an encoded RGB batch of one.

    Args:
        image: RGB in ``[0, 1]``, shape ``(1, 3, H, W)``.

    Returns:
        view: ``(H, W, 3)`` uint8 BGR.
    """
    rgb = (image[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def heat(weight: torch.Tensor, base: np.ndarray) -> np.ndarray:
    """Heat map of a weight over a gray frame.

    Args:
        weight: ``(1, 1, H, W)`` in ``[0, 1]``.
        base: ``(H, W, 3)`` uint8 BGR.

    Returns:
        view: ``(H, W, 3)`` uint8 BGR.
    """
    color = cv2.applyColorMap((weight[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return (0.25 * base + 0.75 * color).astype(np.uint8)


def titled(view: np.ndarray, text: str) -> np.ndarray:
    """Add a title bar.

    Args:
        view: ``(H, W, 3)`` uint8 BGR.
        text: Title.

    Returns:
        view: A titled copy.
    """
    view = view.copy()
    cv2.rectangle(view, (0, 0), (view.shape[1], 64), (0, 0, 0), -1)
    cv2.putText(view, text, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return view


def main() -> None:
    """Compare the two weights on every frame of the list and record the run."""
    args = parse_args()
    split_list = SPLITS_DIR / "lod.json"
    entries = manifest.load(split_list)["splits"][args.split]
    image_folder = IMAGE_SETS["lod-raw-dark"][0]
    cfg = {"weights": str(args.weights), "split": args.split, "frames": len(entries), "otsu_bins": OTSU_BINS,
           "input": "decode -> fast noise estimate -> denoise (as rmvaes.pipeline)"}
    device = torch.device("cuda")
    with start_run(name=args.name, experiment="otsu", config=cfg, runs_dir=args.runs_dir,
                   files={"split": split_list, "segmenter": args.weights}) as run:
        model = load_segmenter(args.weights).to(device)
        sample = set(np.linspace(0, len(entries) - 1, OVERLAYS).round().astype(int).tolist())
        (run.path / "overlays").mkdir()
        rows = []
        with torch.inference_mode():
            for i, entry in enumerate(entries):
                path = args.data_root / image_folder / f"{entry['id']}.png"
                hdr = load_hdr_image(str(path))
                if hdr is None:
                    raise FileNotFoundError(f"讀不到影像：{path}")
                hdr = hdr.to(device)[None]
                denoised, _noise = _denoise_stage(decode_tensor(hdr), None, True)
                seg = extract_dark_weights(encode_tensor(denoised), model)
                otsu = otsu_weights(denoised)
                seg_dark, otsu_dark = seg > 0.5, otsu > 0.5
                union = float((seg_dark | otsu_dark).sum())
                rows.append({
                    "id": entry["id"],
                    "seg_dark": float(seg_dark.float().mean()),
                    "otsu_dark": float(otsu_dark.float().mean()),
                    "iou": float((seg_dark & otsu_dark).sum()) / union if union else 1.0,
                    "mean_abs_diff": float((seg - otsu).abs().mean()),
                    "threshold": otsu_threshold(denoised, otsu),
                })
                if i in sample:
                    gray = cv2.cvtColor(cv2.cvtColor(to_bgr(encode_tensor(denoised)), cv2.COLOR_BGR2GRAY),
                                        cv2.COLOR_GRAY2BGR)
                    fused_seg = process_batch(hdr, model).fused
                    fused_otsu = process_batch(hdr, None, weight_source="otsu").fused
                    row = np.hstack([
                        titled(to_bgr(hdr), f"{entry['id']} input"),
                        titled(heat(seg, gray), "W segmenter"),
                        titled(heat(otsu, gray), f"W Otsu (IoU {rows[-1]['iou']:.2f})"),
                        titled(to_bgr(fused_seg), "fused, segmenter"),
                        titled(to_bgr(fused_otsu), "fused, Otsu"),
                    ])
                    cv2.imwrite(str(run.path / "overlays" / f"{entry['id']}.jpg"),
                                cv2.resize(row, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])

        overall: dict[str, float] = {}
        for key in ("seg_dark", "otsu_dark", "iou", "mean_abs_diff", "threshold"):
            values = np.array([r[key] for r in rows])
            overall[f"{key}_mean"] = float(values.mean())
            for q in (10, 50, 90):
                overall[f"{key}_p{q}"] = float(np.percentile(values, q))
        run.log_metrics(f"lod-{args.split}", overall=overall)
        lines = ["id,seg_dark,otsu_dark,iou,mean_abs_diff,threshold\n"] + [
            f"{r['id']},{r['seg_dark']:.4f},{r['otsu_dark']:.4f},{r['iou']:.4f},{r['mean_abs_diff']:.4f},{r['threshold']:.4f}\n"
            for r in rows
        ]
        (run.path / "frames.csv").write_text("".join(lines), encoding="utf-8")

        print(f"LOD {args.split} {len(rows)} 張（p10 / 中位數 / p90）")
        for key, label in (("seg_dark", "暗區占比（分割模型）"), ("otsu_dark", "暗區占比（Otsu）"),
                           ("iou", "兩者暗區的 IoU"), ("mean_abs_diff", "權重平均絕對差"),
                           ("threshold", "Otsu 門檻（編碼亮度）")):
            print(f"{label}：{overall[key + '_p10']:.3f} / {overall[key + '_p50']:.3f} / {overall[key + '_p90']:.3f}")
        print(f"逐張數字在 {run.path / 'frames.csv'}，疊圖在 {run.path / 'overlays'}")


if __name__ == "__main__":
    main()
