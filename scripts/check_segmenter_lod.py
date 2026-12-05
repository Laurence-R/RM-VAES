"""Compare the old and the new dark segmenter on LOD frames, which have no shadow labels.

    PYTHONPATH=D:/AIProject/ultralytics uv run python scripts/check_segmenter_lod.py \\
        --weights runs/<run>/train/weights/best.pt --data-root D:/datasets

LOD has no masks, so the check is how much of each frame each model calls
dark, and overlays to look at. Each model sees the input it was trained for:
the old ``yolo26n-sem-dark.pt`` the old pipeline's Linear TM (per-image
min-max of the encoded ``RAW_dark``, float), the new one the new pipeline's
segmenter input (:func:`rmvaes.encoding.decode`,
:func:`rmvaes.denoise.denoise_image`, BT.709 encoded to 16 bits, as in
``scripts/make_segmentation_data.py``). Frames come from the fixed LOD ``val``
list. Overlays of a fixed sample stay in the run folder (not committed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics

from rmvaes.datasets import manifest
from rmvaes.datasets.layout import IMAGE_SETS
from rmvaes.denoise import denoise_image
from rmvaes.encoding import decode
from rmvaes.experiment import start_run
from rmvaes.paths import SEGMENTER_WEIGHTS, SPLITS_DIR
from rmvaes.tonemap import linear_tm_gpu
from rmvaes.unprocess import to_uint16

DARK = 1
OVERLAYS = 12


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="在 LOD 上比較舊、新暗區分割模型的遮罩（LOD 沒有遮罩標註，看暗區占比與疊圖）")
    parser.add_argument("--weights", required=True, type=Path, help="新模型權重（scripts/train_segmenter.py 的 best.pt）")
    parser.add_argument("--old-weights", default=SEGMENTER_WEIGHTS, type=Path, help="舊模型權重")
    parser.add_argument("--data-root", required=True, type=Path, help="放 LOD/ 的資料根目錄")
    parser.add_argument("--split", default="val", choices=("train", "val"), help="LOD 清單的哪個 split")
    parser.add_argument("--name", default="segmenter-lod-check", help="run 名稱")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def old_input(encoded: np.ndarray, device: str) -> np.ndarray:
    """The old pipeline's segmenter input: Linear TM of the encoded frame.

    Args:
        encoded: ``RAW_dark`` RGB, float in ``[0, 1]``, shape ``(H, W, 3)``.
        device: Torch device.

    Returns:
        image: BGR float32 in ``[0, 1]``.
    """
    x = torch.from_numpy(np.ascontiguousarray(encoded, dtype=np.float32)).permute(2, 0, 1).to(device)
    return np.ascontiguousarray(linear_tm_gpu(x).permute(1, 2, 0).cpu().numpy()[..., ::-1])


def new_input(encoded: np.ndarray, device: str) -> np.ndarray:
    """The new pipeline's segmenter input: linearize, denoise, encode to 16 bits.

    Args:
        encoded: ``RAW_dark`` RGB, float in ``[0, 1]``, shape ``(H, W, 3)``.
        device: Torch device.

    Returns:
        image: BGR uint16; the frame undenoised when its noise cannot be
        estimated, as in the training data.
    """
    try:
        rgb = to_uint16(denoise_image(decode(encoded.astype(np.float64)), device)[0])
    except ValueError:
        rgb = np.round(encoded * 65535).astype(np.uint16)
    return np.ascontiguousarray(rgb[..., ::-1])


def dark_map(model: ultralytics.YOLO, image: np.ndarray) -> np.ndarray:
    """Dark pixels predicted for one frame, at the frame's size.

    Args:
        model: Semantic segmentation model with class ``1`` dark.
        image: BGR frame.

    Returns:
        dark: Boolean map, shape ``(H, W)``.
    """
    result = model.predict(image, imgsz=640, verbose=False)[0]
    return (result.semantic_mask.data.cpu().numpy() == DARK).reshape(image.shape[:2])


def overlay(image: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """8-bit preview with the dark mask tinted red.

    Args:
        image: Linear TM preview, BGR float in ``[0, 1]``.
        dark: Boolean dark map.

    Returns:
        preview: BGR uint8.
    """
    preview = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    tint = preview.copy()
    tint[dark] = (0, 0, 255)
    return cv2.addWeighted(preview, 0.6, tint, 0.4, 0)


def main() -> None:
    """Run both models on the LOD list and record the dark shares."""
    args = parse_args()
    from ultralytics import YOLO

    split_list = SPLITS_DIR / "lod.json"
    entries = manifest.load(split_list)["splits"][args.split]
    folder = IMAGE_SETS["lod-raw-dark"][0]
    cfg = {"weights": str(args.weights), "old_weights": str(args.old_weights), "split": args.split,
           "frames": len(entries), "ultralytics": ultralytics.__version__, "imgsz": 640,
           "old_input": "linear_tm_gpu(RAW_dark / 65535), float", "new_input": "decode -> denoise_image -> BT.709 encode, 16-bit"}
    with start_run(name=args.name, experiment="segmenter", config=cfg,
                   files={"split": split_list, "weights": args.weights, "old_weights": args.old_weights}) as run:
        old, new = YOLO(str(args.old_weights)), YOLO(str(args.weights))
        sample = set(np.linspace(0, len(entries) - 1, OVERLAYS).round().astype(int).tolist())
        (run.path / "overlays").mkdir()
        rows = []
        for i, entry in enumerate(entries):
            path = args.data_root / folder / f"{entry['id']}.png"
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.dtype != np.uint16:
                raise FileNotFoundError(f"讀不到 16-bit 影像：{path}")
            encoded = raw[..., ::-1].astype(np.float32) / 65535
            preview = old_input(encoded, args.device)
            dark_old = dark_map(old, preview)
            dark_new = dark_map(new, new_input(encoded, args.device))
            rows.append((float(dark_old.mean()), float(dark_new.mean()), float((dark_old & dark_new).sum() / max((dark_old | dark_new).sum(), 1))))
            if i in sample:
                cv2.imwrite(str(run.path / "overlays" / f"{entry['id']}.jpg"),
                            np.hstack([overlay(preview, dark_old), overlay(preview, dark_new)]))
        shares = np.array(rows)
        overall = {}
        for j, model in enumerate(("old", "new")):
            overall |= {f"{model}_dark_mean": float(shares[:, j].mean()), f"{model}_dark_median": float(np.median(shares[:, j])),
                        f"{model}_empty_frames": int((shares[:, j] < 0.01).sum())}
        overall["agreement_iou_mean"] = float(shares[:, 2].mean())
        run.log_metrics(f"lod-{args.split}", overall=overall)
        print(f"LOD {args.split} {len(entries)} 張：暗區平均占比 舊 {overall['old_dark_mean']:.3f}（中位數 {overall['old_dark_median']:.3f}，"
              f"< 1% 的 {overall['old_empty_frames']} 張），新 {overall['new_dark_mean']:.3f}（中位數 {overall['new_dark_median']:.3f}，"
              f"< 1% 的 {overall['new_empty_frames']} 張）；兩者遮罩平均 IoU {overall['agreement_iou_mean']:.3f}")
        print(f"疊圖（左舊、右新）在 {run.path / 'overlays'}")


if __name__ == "__main__":
    main()
