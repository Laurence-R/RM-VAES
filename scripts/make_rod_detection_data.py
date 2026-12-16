"""Write the fixed ROD list as an Ultralytics detection dataset of half-resolution linear RGB (#103).

    uv run python scripts/make_rod_detection_data.py --data-root E:/datasets --out F:/datasets/ROD-det/rgb

Every frame of the chosen splits of ``data/splits/rod.json`` becomes a 16-bit
PNG of linear camera RGB at half resolution (1440 x 928: R, the mean of the
two greens, B; :func:`rmvaes.detector_input.half_rgb_dn`), stored as
``round(16 * sqrt(DN))`` (:func:`rmvaes.detector_input.encode_sqrt`). No
preprocessing is applied here; the detector input transform runs on the GPU
in ``scripts/train_detector.py --input``. The boxes become YOLO labels with
the class ids of :data:`rmvaes.datasets.rod.CLASSES`; normalized coordinates
are the same at full and half resolution.

``--layout bayer`` (#120) writes the four Bayer planes instead (R, Gr, Gb, B at
1440 x 928; :func:`rmvaes.detector_input.bayer_planes_dn`), same coding, for the
learnable preprocessing of #110, which denoises before the greens are averaged.
The four channels are written and read by OpenCV in that array order (OpenCV
keeps the order of a four-channel PNG; ultralytics-hbd swaps only three
channels), and the dataset files carry ``channels: 4``.

Only ``train`` and ``val`` by default: every choice is made on ``val``, and
``test`` stays untouched until the final numbers. The output (not committed)
has ``images/<split>/<id>.png``, ``labels/<split>/<id>.txt``, image lists
``<split>-day.txt`` / ``<split>-night.txt``, and three dataset files:
``data.yaml`` (val on all frames), ``data-day.yaml`` and ``data-night.yaml``
(val on one condition, same train; only for a condition val has frames of).
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

from rmvaes.datasets import manifest
from rmvaes.datasets.rod import CLASSES, RAW_HEIGHT, RAW_WIDTH, read_boxes, read_mosaic
from rmvaes.detector_input import BAYER_ORDER, SQRT_SCALE, bayer_planes_dn, encode_sqrt, half_rgb_dn
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.paths import SPLITS_DIR

PNG_COMPRESSION = 3
"""zlib level: 4.5 MB a frame; higher levels save little and write slower."""

LAYOUTS = ("rgb", "bayer")
"""``rgb``: half-resolution RGB, greens averaged (#103). ``bayer``: the four Bayer planes (#120)."""


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="把 ROD 清單轉成半解析度線性 RGB 的 YOLO 資料（#103）")
    parser.add_argument("--data-root", required=True, type=Path, help="放 ROD/ 的資料根目錄")
    parser.add_argument("--out", required=True, type=Path, help="輸出資料夾（不進版控），必須不存在或是空的")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=("train", "val", "test"),
                        help="要產生的 split，預設 train val；test 留到最後")
    parser.add_argument("--layout", choices=LAYOUTS, default="rgb",
                        help="rgb：半解析度 RGB（#103）；bayer：Bayer 四個平面 R、Gr、Gb、B（#120）")
    parser.add_argument("--limit", type=int, default=None, help="每個 split 只取前幾張（試跑用）")
    parser.add_argument("--processes", type=int, default=min(8, os.cpu_count() or 1), help="平行處理的行程數")
    parser.add_argument("--name", default=None, help="run 名稱，預設 detection-data-<輸出資料夾名>")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層（試跑時可指到暫存資料夾）")
    return parser.parse_args()


def yolo_lines(boxes: list[tuple[str, list[float]]], width: int = RAW_WIDTH, height: int = RAW_HEIGHT) -> list[str]:
    """Turn ROD boxes into YOLO label lines.

    Args:
        boxes: ``(class, [x1, y1, x2, y2])`` in pixels of the full frame.
        width: Full frame width.
        height: Full frame height.

    Returns:
        lines: ``"<class id> <cx> <cy> <w> <h>"`` normalized to ``[0, 1]``; boxes are clipped to the frame,
        and boxes left without area are dropped.
    """
    lines = []
    for name, (x1, y1, x2, y2) in boxes:
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def frame_codes(mosaic: np.ndarray, layout: str) -> np.ndarray:
    """PNG codes of one frame, in the channel order OpenCV writes.

    Args:
        mosaic: RGGB mosaic in DN.
        layout: One of :data:`LAYOUTS`.

    Returns:
        codes: ``uint16`` array ``(H / 2, W / 2, C)``: BGR for ``rgb`` (OpenCV's order, swapped back to RGB when
        read), :data:`rmvaes.detector_input.BAYER_ORDER` for ``bayer``.

    Raises:
        ValueError: ``layout`` is unknown.
    """
    if layout == "rgb":
        return np.ascontiguousarray(encode_sqrt(half_rgb_dn(mosaic))[..., ::-1])
    if layout == "bayer":
        return encode_sqrt(bayer_planes_dn(mosaic))
    raise ValueError(f"未知的格式：{layout}，可用的是 {LAYOUTS}")


def convert(job: tuple[Path, Path, Path, Path, str]) -> tuple[int, int]:
    """Convert one frame and its labels.

    Args:
        job: ``(raw file, label file, output PNG, output label, layout)``.

    Returns:
        counts: Boxes read and boxes written.

    Raises:
        RuntimeError: The PNG could not be written.
    """
    raw, label, png, txt, layout = job
    if not cv2.imwrite(str(png), frame_codes(read_mosaic(raw), layout), [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]):
        raise RuntimeError(f"寫不出影像：{png}")
    boxes = read_boxes(label)
    lines = yolo_lines(boxes)
    txt.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return len(boxes), len(lines)


def main() -> None:
    """Convert every frame of the chosen splits and write labels, image lists, and dataset files."""
    args = parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"輸出資料夾不是空的：{args.out}；換一個資料夾，不要覆蓋已經訓練過的資料")
    split_list = SPLITS_DIR / "rod.json"
    splits = manifest.load(split_list)["splits"]
    coding = f"16-bit PNG of round({SQRT_SCALE:g} * sqrt(DN))"
    storage = {"rgb": f"half-resolution linear camera RGB, {coding}, BGR order",
               "bayer": f"four Bayer planes at half resolution, {coding}, OpenCV array order {'/'.join(BAYER_ORDER)}"}
    cfg = {"splits": args.splits, "out": str(args.out), "limit": args.limit, "classes": list(CLASSES),
           "layout": args.layout, "storage": storage[args.layout], "png_compression": PNG_COMPRESSION}
    name = args.name or f"detection-data-{args.out.name}"
    with start_run(name=name, experiment="detection-data", config=cfg, runs_dir=args.runs_dir,
                   files={"split": split_list}) as run, Pool(args.processes) as pool:
        counts: dict[str, dict[str, int]] = {}
        for split in args.splits:
            entries = splits[split][: args.limit]
            (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
            (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
            jobs, lists = [], {"day": [], "night": []}
            for entry in entries:
                files = entry["files"]
                raw = next(f for f in files if f.endswith(".raw"))
                label = next(f for f in files if not f.endswith(".raw"))
                png = args.out / "images" / split / f"{entry['id']}.png"
                jobs.append((args.data_root / raw, args.data_root / label, png,
                             args.out / "labels" / split / f"{entry['id']}.txt", args.layout))
                lists[entry["condition"]].append(f"./images/{split}/{entry['id']}.png")
            read = written = 0
            for done, (n_read, n_written) in enumerate(pool.imap_unordered(convert, jobs, chunksize=4), start=1):
                read, written = read + n_read, written + n_written
                print(f"{split}：{done} / {len(jobs)}", end="\r")
            for condition, paths in lists.items():
                (args.out / f"{split}-{condition}.txt").write_text("".join(p + "\n" for p in paths), encoding="utf-8")
            counts[split] = {condition: len(paths) for condition, paths in lists.items()}
            run.log_metrics(f"data-{split}", overall={
                "images": len(jobs), "day": len(lists["day"]), "night": len(lists["night"]),
                "boxes": written, "boxes_dropped": read - written})
            print(f"{split}：{len(jobs)} 張（日 {len(lists['day'])}、夜 {len(lists['night'])}），{written} 個框"
                  f"（去掉 {read - written} 個沒有面積的框）")
        base = {"path": str(args.out.resolve()).replace("\\", "/"), "names": dict(enumerate(CLASSES))}
        extra = {"channels": len(BAYER_ORDER)} if args.layout == "bayer" else {}
        variants = {"data.yaml": {s: f"images/{s}" for s in args.splits}}
        if "train" in args.splits and "val" in args.splits:
            for condition in ("day", "night"):
                if counts["val"][condition]:
                    variants[f"data-{condition}.yaml"] = {"train": "images/train", "val": f"val-{condition}.txt"}
        for file_name, split_paths in variants.items():
            with open(args.out / file_name, "w", encoding="utf-8") as handle:
                yaml.safe_dump({"path": base["path"], **split_paths, **extra, "names": base["names"]}, handle,
                               allow_unicode=True, sort_keys=False)
        print(f"資料在 {args.out}")


if __name__ == "__main__":
    main()
