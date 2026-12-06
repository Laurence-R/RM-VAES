"""Turn the synthetic SBU-LOD images into an Ultralytics semantic-segmentation dataset for the HBD dark segmenter.

    uv run python scripts/make_segmentation_data.py --source D:/datasets/SBU-LOD --out D:/datasets/SBU-LOD-seg

The segmenter of the new pipeline sees frames after linearization and
denoising, BT.709-encoded again. Every synthetic image goes the same way:
:func:`rmvaes.encoding.decode`, :func:`rmvaes.denoise.denoise_image` with the
image's own noise estimate, then encoded to 16 bits like ``RAW_dark``. Masks
become class ids, ``0`` bright and ``1`` dark (shadow), the names of the old
segmenter. A fixed tenth of SBU train becomes ``val`` for choosing the epoch;
SBU test is kept for the final numbers only.

The output (not committed) has ``images/<split>/<name>.png``,
``masks/<split>/<name>.png`` and ``data.yaml``; the run folder records the
counts and the images whose noise could not be estimated (they are kept
without denoising).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from rmvaes import config
from rmvaes.denoise import denoise_image
from rmvaes.encoding import decode
from rmvaes.experiment import start_run
from rmvaes.unprocess import to_uint16

CLASS_NAMES = {0: "bright", 1: "dark"}
VAL_SHARE = 0.1


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="把合成的 SBU-LOD 轉成 Ultralytics 語意分割資料集（先降噪，和新管線一致）")
    parser.add_argument("--source", required=True, type=Path, help="scripts/unprocess_sbu.py 的輸出資料夾")
    parser.add_argument("--out", required=True, type=Path, help="輸出資料夾（不在 repo 裡）")
    parser.add_argument("--name", default="segmentation-data", help="run 名稱")
    parser.add_argument("--seed", type=int, default=0, help="從 train 抽 val 的 seed")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="降噪用的裝置")
    parser.add_argument("--workers", type=int, default=6, help="平行處理的行程數")
    return parser.parse_args()


def assign_splits(names: list[str], seed: int) -> dict[str, str]:
    """Pick a fixed share of SBU train as validation.

    Args:
        names: Image names of SBU train, sorted.
        seed: Seed of the draw.

    Returns:
        split: ``train`` or ``val`` per name.
    """
    chosen = set(np.random.default_rng(seed).choice(len(names), size=round(len(names) * VAL_SHARE), replace=False).tolist())
    return {name: "val" if i in chosen else "train" for i, name in enumerate(names)}


def convert(job: tuple[Path, Path, str], out: Path, device: str) -> dict[str, Any]:
    """Denoise one synthetic image and write it and its mask into the dataset.

    Args:
        job: Image path, mask path and target split.
        out: Dataset root.
        device: Torch device for denoising.

    Returns:
        row: ``name``, ``split``, ``dark`` (share of dark pixels) and
        ``denoised`` (``False`` when the noise could not be estimated).
    """
    torch.set_num_threads(1)
    image_path, mask_path, split = job
    encoded = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if encoded is None or encoded.dtype != np.uint16 or mask is None:
        raise FileNotFoundError(f"讀不到 16-bit 影像或遮罩：{image_path}")
    linear = decode(encoded[..., ::-1].astype(np.float64) / 65535)
    try:
        result = to_uint16(denoise_image(linear, device)[0])
        denoised = True
    except ValueError:
        result = encoded[..., ::-1]
        denoised = False
    labels = (mask >= 128).astype(np.uint8)
    cv2.imwrite(str(out / "images" / split / image_path.name), np.ascontiguousarray(result[..., ::-1]))
    cv2.imwrite(str(out / "masks" / split / image_path.name), labels)
    return {"name": image_path.stem, "split": split, "dark": float(labels.mean()), "denoised": denoised}


def main() -> None:
    """Build the dataset and its ``data.yaml``."""
    args = parse_args()
    train_names = sorted(p.stem for p in (args.source / "train" / "images").glob("*.png"))
    test_names = sorted(p.stem for p in (args.source / "test" / "images").glob("*.png"))
    if not train_names or not test_names:
        raise FileNotFoundError(f"找不到合成影像：{args.source}")
    splits = assign_splits(train_names, args.seed)
    jobs = [(args.source / "train" / "images" / f"{n}.png", args.source / "train" / "masks" / f"{n}.png", splits[n]) for n in train_names]
    jobs += [(args.source / "test" / "images" / f"{n}.png", args.source / "test" / "masks" / f"{n}.png", "test") for n in test_names]
    for kind in ("images", "masks"):
        for split in ("train", "val", "test"):
            (args.out / kind / split).mkdir(parents=True, exist_ok=True)
    data = {"path": str(args.out.resolve()).replace("\\", "/"), "train": "images/train", "val": "images/val",
            "test": "images/test", "masks_dir": "masks", "names": CLASS_NAMES}
    cfg = {"source": str(args.source), "out": str(args.out), "seed": args.seed, "val_share": VAL_SHARE,
           "classes": CLASS_NAMES, "input": "decode -> denoise_image -> BT.709 encode, 16-bit",
           "denoise": {"radius": config.DENOISE_RADIUS, "eps": config.DENOISE_EPS}, "data_yaml": data}
    with start_run(name=args.name, experiment="segmenter", config=cfg) as run:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(partial(convert, out=args.out, device=args.device), jobs, chunksize=16))
        with open(args.out / "data.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)
        for split in ("train", "val", "test"):
            chosen = [r for r in rows if r["split"] == split]
            run.log_metrics(split, overall={"images": len(chosen), "not_denoised": sum(not r["denoised"] for r in chosen),
                                            "dark_share_mean": float(np.mean([r["dark"] for r in chosen]))})
            print(f"{split}：{len(chosen)} 張，無法估計雜訊（未降噪）{sum(not r['denoised'] for r in chosen)} 張，"
                  f"暗區平均占比 {np.mean([r['dark'] for r in chosen]):.3f}")
        print(f"資料集在 {args.out}，設定檔 {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
