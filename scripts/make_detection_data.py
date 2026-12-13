"""Run the pipeline over the fixed LOD list and write an Ultralytics detection dataset for the HBD detector (#44).

    uv run python scripts/make_detection_data.py --data-root D:/datasets --out D:/datasets/LOD-det/c1

Every ``RAW_dark`` frame of the chosen splits goes through
:func:`rmvaes.pipeline.process_batch` with the options of one ablation
combination (``--otsu`` or ``--uniform``, ``--no-denoise``, ``--protect``), and is written as a 16-bit PNG
with the same BT.709 encoding as the input. The VOC boxes become YOLO labels
with the class ids of :data:`rmvaes.eval.detection.LOD_CLASSES`.

Only ``train`` and ``val`` by default: every choice is made on ``val``, and
``test`` stays untouched until the final numbers. The output (not committed)
has ``images/<split>/<id>.png``, ``labels/<split>/<id>.txt`` and ``data.yaml``;
the run folder records the options, the counts and the frames left undenoised.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
import yaml

from rmvaes.datasets import manifest
from rmvaes.datasets.layout import IMAGE_SETS, LOD_RAW_DARK_ANNOTATIONS
from rmvaes.datasets.lod import read_voc_boxes
from rmvaes.eval.detection import LOD_CLASSES
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.io import load_hdr_image, to_uint16_bgr
from rmvaes.paths import PROTECTOR_WEIGHTS, SEGMENTER_WEIGHTS, SPLITS_DIR
from rmvaes.pipeline import process_batch
from rmvaes.protector import load_protector
from rmvaes.segmenter import load_segmenter

BATCH = 8


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="用管線處理 LOD 清單，產生 HBD 偵測器的訓練資料（#44）")
    parser.add_argument("--data-root", required=True, type=Path, help="放 LOD/ 的資料根目錄")
    parser.add_argument("--out", required=True, type=Path, help="輸出資料夾（不進版控），必須不存在或是空的")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=("train", "val", "test"),
                        help="要產生的 split，預設 train val；test 留到最後")
    parser.add_argument("--weights", default=SEGMENTER_WEIGHTS, type=Path, help="HBD 暗區分割模型")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--otsu", action="store_true", help="暗區權重改用亮度的 Otsu 門檻（#58 的消融）")
    source.add_argument("--uniform", action="store_true", help="暗區權重全為 1，整張增強（#91 的對照組）")
    parser.add_argument("--no-denoise", action="store_true", help="不估雜訊也不降噪（#59 的消融）")
    parser.add_argument("--protect", action="store_true", help="加上 YOLO-seg 物體保護（#57 的消融）")
    parser.add_argument("--protector", default=PROTECTOR_WEIGHTS, type=Path, help="物體保護模型 .pt，engine 放在旁邊")
    parser.add_argument("--name", default=None, help="run 名稱，預設 detection-data-<輸出資料夾名>")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層（試跑時可指到暫存資料夾）")
    return parser.parse_args()


def yolo_lines(boxes: list[tuple[str, list[float]]], width: int, height: int) -> list[str]:
    """Turn VOC boxes into YOLO label lines.

    Args:
        boxes: ``(class, [xmin, ymin, xmax, ymax])`` in pixels.
        width: Image width.
        height: Image height.

    Returns:
        lines: ``"<class id> <cx> <cy> <w> <h>"`` normalized to ``[0, 1]``.

    Raises:
        ValueError: A class is not one of the LOD classes.
    """
    lines = []
    for name, (x1, y1, x2, y2) in boxes:
        if name not in LOD_CLASSES:
            raise ValueError(f"不認得的類別：{name}")
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(f"{LOD_CLASSES.index(name)} {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def main() -> None:
    """Process every frame of the chosen splits and write images, labels and ``data.yaml``."""
    args = parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"輸出資料夾不是空的：{args.out}；換一個資料夾，不要覆蓋已經訓練過的資料")
    split_list = SPLITS_DIR / "lod.json"
    splits = manifest.load(split_list)["splits"]
    image_folder = IMAGE_SETS["lod-raw-dark"][0]
    weight_source = "otsu" if args.otsu else "uniform" if args.uniform else "segmenter"
    options = {"weight_source": weight_source, "denoise": not args.no_denoise,
               "protect": args.protect}
    cfg = {
        "splits": args.splits, "out": str(args.out), "weights": str(args.weights) if weight_source == "segmenter" else None,
        "pipeline": options,
        "protector": str(args.protector) if args.protect else None, "classes": list(LOD_CLASSES),
        "encoding": "BT.709 like RAW_dark, 16-bit PNG", "batch": BATCH,
    }
    files = {"split": split_list}
    if weight_source == "segmenter":
        files["segmenter"] = args.weights
    if args.protect:
        files["protector_engine"] = args.protector.with_suffix(".engine")
    name = args.name or f"detection-data-{args.out.name}"
    device = torch.device("cuda")
    with start_run(name=name, experiment="detection-data", config=cfg, runs_dir=args.runs_dir, files=files) as run:
        model = load_segmenter(args.weights).to(device) if weight_source == "segmenter" else None
        protector = load_protector(args.protector) if args.protect else None
        undenoised: list[str] = []
        with torch.inference_mode():
            for split in args.splits:
                entries = splits[split]
                (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
                (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
                boxes_total, skipped_before = 0, len(undenoised)
                for start in range(0, len(entries), BATCH):
                    chunk = entries[start : start + BATCH]
                    frames = []
                    for entry in chunk:
                        path = args.data_root / image_folder / f"{entry['id']}.png"
                        hdr = load_hdr_image(str(path))
                        if hdr is None:
                            raise FileNotFoundError(f"讀不到影像：{path}")
                        frames.append(hdr)
                    result = process_batch(torch.stack(frames).to(device), model, denoise=options["denoise"],
                                           protector=protector, weight_source=options["weight_source"])
                    if result.noise is not None:
                        undenoised += [e["id"] for e, ok in zip(chunk, result.noise.valid.tolist()) if not ok]
                    for entry, image in zip(chunk, result.fused):
                        height, width = image.shape[-2:]
                        cv2.imwrite(str(args.out / "images" / split / f"{entry['id']}.png"), to_uint16_bgr(image))
                        boxes = read_voc_boxes(args.data_root / LOD_RAW_DARK_ANNOTATIONS / f"{entry['id']}.xml")
                        lines = yolo_lines(boxes, width, height)
                        boxes_total += len(lines)
                        (args.out / "labels" / split / f"{entry['id']}.txt").write_text(
                            "".join(line + "\n" for line in lines), encoding="utf-8")
                    print(f"{split}：{min(start + BATCH, len(entries))} / {len(entries)}", end="\r")
                run.log_metrics(f"data-{split}", overall={
                    "images": len(entries), "boxes": boxes_total, "undenoised": len(undenoised) - skipped_before})
                print(f"{split}：{len(entries)} 張、{boxes_total} 個框")
        data = {"path": str(args.out.resolve()).replace("\\", "/"), **{s: f"images/{s}" for s in args.splits},
                "names": dict(enumerate(LOD_CLASSES))}
        with open(args.out / "data.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)
        (run.path / "undenoised.txt").write_text("".join(i + "\n" for i in undenoised), encoding="utf-8")
        print(f"不降噪的影像 {len(undenoised)} 張；資料在 {args.out}")


if __name__ == "__main__":
    main()
