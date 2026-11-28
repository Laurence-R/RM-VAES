"""Experiment A: render each method, run one fixed COCO-pretrained detector, score it.

    uv run python scripts/experiment_a.py --data-root E:/datasets --dataset rod --split tune \\
        --methods baseline linear reinhard clahe l-r --white-points 99 99.5 99.9 100 --name rod-tune-white-point

Each call is one run folder under ``runs/``. Every frame is read once and every
(method, white point) pair is rendered from it. Each file is checked against
the SHA-256 in ``data/splits/`` while it is read. Metrics go to ``metrics.json``
under labels ``<method>/<white point>/<subset>/<ego>``. On ROD every pair is
scored twice from the same predictions: ``ego-mask`` treats the visible ego
vehicle (``rmvaes.datasets.rod_ego``) as an ignore region and is the main
result; ``no-mask`` is the sensitivity analysis. LOD has only ``no-mask``. The
predictions of every pair are kept in the run folder (not committed) for
bootstrap comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from rmvaes.baselines.isp import GAMMA, simple_isp
from rmvaes.datasets import manifest as lists
from rmvaes.datasets import rod
from rmvaes.datasets.lod import read_voc_boxes
from rmvaes.datasets.rod_ego import EGO_TEMPLATES, ego_mask, ego_template
from rmvaes.device import get_device
from rmvaes.eval.detection import COCO_FOR_LOD, COCO_FOR_ROD, LOD_CLASSES, ROD_CLASSES, ROD_IGNORED
from rmvaes.eval.metrics import build_match_table, score_table, summed_area
from rmvaes.experiment import start_run
from rmvaes.experiment.environment import file_sha256
from rmvaes.methods import HDR_METHODS, render, to_uint8
from rmvaes.paths import RUNS_DIR, SPLITS_DIR, WEIGHTS_DIR
from rmvaes.segmenter import load_segmenter

DETECTOR = WEIGHTS_DIR / "yolo26l.pt"
DETECTOR_SHA256 = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
IMGSZ = {"rod": 1280, "lod": 640}
CONF, NMS_IOU, MAX_DET = 0.001, 0.7, 300
METHODS = ("baseline", *HDR_METHODS)
LOD_HDR_SCALE = 65535.0


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="實驗 A：固定預訓練偵測器，只換前處理")
    parser.add_argument("--data-root", required=True, help="含 ROD/ 與 LOD/ 的資料夾")
    parser.add_argument("--dataset", required=True, choices=["rod", "lod"])
    parser.add_argument("--split", required=True, help="清單裡的 split，例如 rod 的 tune / test、lod 的 val / test")
    parser.add_argument("--methods", nargs="+", required=True, choices=METHODS)
    parser.add_argument("--white-points", nargs="*", type=float, default=[], help="ROD 的白點百分位，例如 99.5")
    parser.add_argument("--name", required=True, help="run 名稱")
    parser.add_argument("--batch", type=int, default=4, help="每批影像數")
    parser.add_argument("--limit", type=int, default=0, help="只跑前幾張（冒煙測試）")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR), help="run 資料夾的上層；冒煙測試請指到暫存區")
    args = parser.parse_args()
    if args.dataset == "rod" and not args.white_points:
        parser.error("ROD 需要 --white-points")
    if args.dataset == "lod" and args.white_points:
        parser.error("LOD 的 HDR 固定除以 65535，不接受 --white-points")
    return args


def white_label(point: float | None) -> str:
    """Label of one white point in metric names and file names.

    Args:
        point: Percentile, or ``None`` for LOD.

    Returns:
        label: ``p99.5``, ``p100``, or ``raw`` for LOD.
    """
    return "raw" if point is None else f"p{point:g}"


def checked_bytes(root: Path, relative: str, expected: str) -> bytes:
    """Read a file and confirm it is the one in the list.

    Args:
        root: Data root.
        relative: Path from the list.
        expected: SHA-256 from the list.

    Returns:
        data: File content.

    Raises:
        ValueError: The content differs from the list.
    """
    data = (root / relative).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"檔案內容和清單不同：{relative}")
    return data


def load_rod(root: Path, entry: dict[str, Any], points: list[float]) -> dict[str, Any]:
    """Read one ROD frame and prepare every white point.

    Args:
        root: Data root.
        entry: List entry.
        points: White-point percentiles.

    Returns:
        frame: ``gt``, ``ignore``, ``ego`` (template name), ``levels``, and per white
        point ``hdr`` (float RGB) and ``baseline`` (uint8 RGB).

    Raises:
        ValueError: A file differs from the list, has an unknown class, or has no ego template.
    """
    raw_path = next(path for path in entry["files"] if path.endswith(".raw"))
    label_path = next(path for path in entry["files"] if not path.endswith(".raw"))
    mosaic = rod.decode_mosaic(checked_bytes(root, raw_path, entry["files"][raw_path]), raw_path)
    checked_bytes(root, label_path, entry["files"][label_path])
    boxes = rod.read_boxes(root / label_path)
    unknown = {name for name, _ in boxes} - set(ROD_CLASSES) - set(ROD_IGNORED)
    if unknown:
        raise ValueError(f"{entry['id']} 有未知類別：{sorted(unknown)}")
    levels = rod.white_levels(mosaic, points)
    hdr = {point: rod.linear_rgb(mosaic, level) for point, level in zip(points, levels)}
    return {
        "gt": [(name, box) for name, box in boxes if name in ROD_CLASSES],
        "ignore": [box for name, box in boxes if name in ROD_IGNORED],
        "ego": ego_template(entry["id"]),
        "levels": levels,
        "hdr": hdr,
        "baseline": {point: simple_isp(image) for point, image in hdr.items()},
    }


def load_lod(root: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Read one LOD frame: camera JPEG, 16-bit RAW PNG, and annotation.

    Args:
        root: Data root.
        entry: List entry.

    Returns:
        frame: Same keys as :func:`load_rod`, with ``None`` as the only white point.

    Raises:
        ValueError: A file differs from the list or cannot be decoded.
    """
    files = entry["files"]
    jpg = next(path for path in files if path.lower().endswith(".jpg"))
    png = next(path for path in files if path.lower().endswith(".png"))
    xml = next(path for path in files if path.lower().endswith(".xml"))
    rgb = cv2.imdecode(np.frombuffer(checked_bytes(root, jpg, files[jpg]), np.uint8), cv2.IMREAD_COLOR)
    raw = cv2.imdecode(np.frombuffer(checked_bytes(root, png, files[png]), np.uint8), cv2.IMREAD_UNCHANGED)
    checked_bytes(root, xml, files[xml])
    if rgb is None or raw is None or raw.dtype != np.uint16:
        raise ValueError(f"{entry['id']} 的影像無法解碼或不是 16-bit")
    boxes = read_voc_boxes(root / xml)
    return {
        "gt": boxes,
        "ignore": [],
        "ego": None,
        "levels": [LOD_HDR_SCALE],
        "hdr": {None: np.ascontiguousarray(raw[..., ::-1]).astype(np.float32) / LOD_HDR_SCALE},
        "baseline": {None: np.ascontiguousarray(rgb[..., ::-1])},
    }


def detect(detector: YOLO, images: list[np.ndarray], imgsz: int) -> list[list[tuple[str, float, list[float]]]]:
    """Run the fixed detector on RGB images.

    Args:
        detector: COCO-pretrained YOLO.
        images: uint8 RGB arrays.
        imgsz: Inference size.

    Returns:
        predictions: Per image, ``(COCO class, confidence, xyxy)`` in image pixels.
    """
    bgr = [np.ascontiguousarray(image[..., ::-1]) for image in images]
    results = detector.predict(
        bgr, imgsz=imgsz, conf=CONF, iou=NMS_IOU, max_det=MAX_DET, verbose=False, batch=len(bgr)
    )
    output = []
    for result in results:
        boxes = result.boxes
        names = [result.names[int(c)] for c in boxes.cls.cpu().numpy()]
        scores = boxes.conf.cpu().numpy().astype(np.float32)
        coords = boxes.xyxy.cpu().numpy().astype(np.float32)
        output.append([(n, float(s), [float(v) for v in b]) for n, s, b in zip(names, scores, coords)])
    return output


def save_predictions(path: Path, ids: list[str], predictions: list[list[tuple[str, float, list[float]]]]) -> None:
    """Store the predictions of one (method, white point) pair.

    Args:
        path: Destination ``.npz``.
        ids: Frame ids in order.
        predictions: Per frame, ``(COCO class, confidence, xyxy)``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [(index, *item) for index, items in enumerate(predictions) for item in items]
    np.savez_compressed(
        path,
        ids=np.array(ids),
        image=np.array([f[0] for f in flat], dtype=np.int32),
        name=np.array([f[1] for f in flat]),
        score=np.array([f[2] for f in flat], dtype=np.float32),
        box=np.array([f[3] for f in flat], dtype=np.float32).reshape(-1, 4),
    )


def main() -> None:
    """Render, detect, score, and record one experiment A run."""
    args = parse_args()
    root = Path(args.data_root)
    list_path = SPLITS_DIR / f"{args.dataset}.json"
    entries = lists.load(list_path)["splits"][args.split]
    if args.limit:
        entries = entries[: args.limit]
    if file_sha256(DETECTOR) != DETECTOR_SHA256:
        raise SystemExit(f"偵測器權重和紀錄的 SHA-256 不同：{DETECTOR}")
    points: list[float | None] = list(args.white_points) if args.dataset == "rod" else [None]
    configs = [(method, point) for method in args.methods for point in points]
    mapping, classes = (COCO_FOR_ROD, ROD_CLASSES) if args.dataset == "rod" else (COCO_FOR_LOD, LOD_CLASSES)
    config = {
        "experiment": "A",
        "dataset": args.dataset,
        "split": args.split,
        "frames": len(entries),
        "methods": list(args.methods),
        "white_points": [white_label(p) for p in points],
        "detector": DETECTOR.name,
        "imgsz": IMGSZ[args.dataset],
        "conf": CONF,
        "nms_iou": NMS_IOU,
        "max_det": MAX_DET,
        "baseline_gamma": GAMMA if args.dataset == "rod" else None,
        "scored_classes": list(classes),
        "ignored_classes": list(ROD_IGNORED) if args.dataset == "rod" else [],
        "class_map": mapping,
        "ego_scoring": ["ego-mask", "no-mask"] if args.dataset == "rod" else ["no-mask"],
        "ego_templates": EGO_TEMPLATES if args.dataset == "rod" else {},
        "limit": args.limit,
    }
    with start_run(
        name=args.name,
        experiment="experiment-a",
        config=config,
        files={"split_list": list_path, "detector": DETECTOR},
        runs_dir=Path(args.runs_dir),
    ) as run:
        device = get_device()
        detector = YOLO(str(DETECTOR))
        segmenter = load_segmenter().to(device) if "l-r" in args.methods else None
        predictions: dict[tuple[str, float | None], list] = {c: [] for c in configs}
        truth: list[dict[str, Any]] = []
        levels: list[list[float]] = []

        def load(entry: dict[str, Any]) -> dict[str, Any]:
            return load_rod(root, entry, points) if args.dataset == "rod" else load_lod(root, entry)

        batches = [entries[i : i + args.batch] for i in range(0, len(entries), args.batch)]
        started = time.time()
        with ThreadPoolExecutor(max_workers=args.batch) as pool:
            pending = list(pool.map(load, batches[0])) if batches else []
            for number in range(len(batches)):
                frames = pending
                upcoming = pool.map(load, batches[number + 1]) if number + 1 < len(batches) else iter(())
                for point in points:
                    hdr = None
                    if any(m in HDR_METHODS for m in args.methods):
                        stacked = np.stack([frame["hdr"][point] for frame in frames]).transpose(0, 3, 1, 2)
                        hdr = torch.from_numpy(np.ascontiguousarray(stacked)).to(device)
                    for method in args.methods:
                        if method == "baseline":
                            images = [frame["baseline"][point] for frame in frames]
                        else:
                            images = list(to_uint8(render(method, hdr, segmenter)))
                        predictions[(method, point)] += detect(detector, images, IMGSZ[args.dataset])
                    del hdr
                truth += [{"gt": frame["gt"], "ignore": frame["ignore"], "ego": frame["ego"]} for frame in frames]
                levels += [frame["levels"] for frame in frames]
                pending = list(upcoming)
                done = min((number + 1) * args.batch, len(entries))
                rate = done / (time.time() - started)
                print(f"{done}/{len(entries)} 張（{rate:.2f} 張/秒）", flush=True)

        ids = [entry["id"] for entry in entries]
        subsets = {"all": list(range(len(entries)))}
        if args.dataset == "rod":
            for condition in ("day", "night"):
                subsets[condition] = [i for i, entry in enumerate(entries) if entry["condition"] == condition]
        np.savez_compressed(run.file("white_levels.npz"), ids=np.array(ids), levels=np.array(levels))
        areas = {name: summed_area(ego_mask(name)) for name in EGO_TEMPLATES} if args.dataset == "rod" else {}
        variants = {"no-mask": [None] * len(entries)}
        if args.dataset == "rod":
            variants = {"ego-mask": [areas[t["ego"]] for t in truth], **variants}
        print(f"\n{'方法':10s} {'白點':6s} {'車身':8s} " + " ".join(f"{s:>16s}" for s in subsets))
        for method, point in configs:
            found = predictions[(method, point)]
            save_predictions(run.file(f"predictions/{method}_{white_label(point)}.npz"), ids, found)
            for variant, regions in variants.items():
                images = [
                    {
                        "gt": truth[i]["gt"],
                        "ignore": truth[i]["ignore"],
                        "ignore_area": regions[i],
                        "pred": [(mapping[n], s, b) for n, s, b in found[i] if n in mapping],
                    }
                    for i in range(len(entries))
                ]
                cells = []
                for subset, members in subsets.items():
                    scores = score_table(build_match_table([images[i] for i in members], classes))
                    if scores["overall"]["map50"] is None:
                        cells.append(f"{'—':>16s}")
                        continue
                    label = f"{method}/{white_label(point)}/{subset}/{variant}"
                    run.log_metrics(label, scores["overall"], scores["per_class"])
                    cells.append(f"{scores['overall']['map50']:.3f} / {scores['overall']['map50_95']:.3f}")
                print(f"{method:10s} {white_label(point):6s} {variant:8s} " + " ".join(cells))
        print("（每格是 mAP50 / mAP50-95；ROD 的主要結果是 ego-mask，no-mask 是敏感度分析）")


if __name__ == "__main__":
    main()
