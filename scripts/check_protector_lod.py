"""How much of each LOD object does the pipeline's protector take out of the dark-region weight (#57)?

    uv run python scripts/check_protector_lod.py --data-root D:/datasets

The protector (:mod:`rmvaes.protector`, a COCO-pretrained YOLO26n-seg) reads the
same denoised BT.709-encoded frame as the dark segmenter; the fusion uses
``W' = W × (1 − M)`` with ``M`` its soft object mask. Every frame of the fixed
LOD list goes through the pipeline's own steps (decode, fast noise estimate,
denoise, encode, ``extract_dark_weights``, ``detect_objects``), once per
threshold. LOD has boxes, not masks, so the scores are per ground-truth box:

- recall: some candidate above the threshold (any class) overlaps the box with IoU ≥ 0.5;
- class recall: the same with the LOD class of the candidate equal to the box's;
- coverage: mean of ``M`` over the box;
- dark coverage: mean of ``M`` over the pixels inside boxes with ``W > 0.5``
  (dark objects the pipeline would brighten);
- weight removed: ``sum(W · M) / sum(W)`` over the frame.

Latency is ``detect_objects`` alone on one frame (CUDA events); the end-to-end
cost comes from ``scripts/benchmark.py --protect``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from rmvaes.config import PROTECT_CONF, PROTECT_MAX_OBJECTS
from rmvaes.datasets import manifest
from rmvaes.datasets.layout import IMAGE_SETS
from rmvaes.datasets.lod import read_voc_boxes
from rmvaes.encoding import decode_tensor, encode_tensor
from rmvaes.eval.detection import LOD_CLASSES, map_class_name
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.io import load_hdr_image
from rmvaes.paths import PROTECTOR_WEIGHTS, SEGMENTER_WEIGHTS, SPLITS_DIR
from rmvaes.pipeline import _denoise_stage
from rmvaes.protector import detect_objects, load_protector
from rmvaes.segmenter import extract_dark_weights, load_segmenter

THRESHOLDS = (PROTECT_CONF, 0.25)
IOU = 0.5
OVERLAYS = 12
LATENCY_ITERS = 200


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="在 LOD 上量管線物體保護（YOLO-seg）的召回率、覆蓋率與延遲（#57）")
    parser.add_argument("--protector", default=PROTECTOR_WEIGHTS, type=Path, help="物體保護模型 .pt，engine 放在旁邊")
    parser.add_argument("--segmenter", default=SEGMENTER_WEIGHTS, type=Path, help="HBD 暗區分割模型")
    parser.add_argument("--data-root", required=True, type=Path, help="放 LOD/ 的資料根目錄")
    parser.add_argument("--split", default="val", choices=("train", "val"), help="LOD 清單的哪個 split")
    parser.add_argument("--name", default="protector-lod", help="run 名稱")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層（試跑時可指到暫存資料夾）")
    return parser.parse_args()


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of xyxy boxes.

    Args:
        a: ``(n, 4)``.
        b: ``(m, 4)``.

    Returns:
        iou: ``(n, m)``.
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def overlay(view: np.ndarray, weight: torch.Tensor, gt: list[tuple[str, list[float]]]) -> np.ndarray:
    """Paint a weight in red over a display image, with the ground-truth boxes in white.

    Args:
        view: uint8 BGR display image.
        weight: ``(H, W)`` in ``[0, 1]``.
        gt: Ground-truth boxes.

    Returns:
        image: uint8 BGR.
    """
    w = weight.cpu().numpy()[..., None]
    out = (view * (1 - 0.6 * w) + np.array([0, 0, 255]) * 0.6 * w).astype(np.uint8)
    for _name, (x1, y1, x2, y2) in gt:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
    return out


def display(encoded: torch.Tensor) -> np.ndarray:
    """uint8 BGR view of an encoded frame, stretched so dark frames are visible.

    Args:
        encoded: RGB in ``[0, 1]``, shape ``(1, 3, H, W)``.

    Returns:
        view: ``(H, W, 3)`` uint8 BGR.
    """
    image = encoded[0, [2, 1, 0]].permute(1, 2, 0)
    image = image / image.quantile(0.99).clamp_min(1e-6)
    return (image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def measure_latency(encoded: torch.Tensor, protector) -> dict[str, float]:
    """Time ``detect_objects`` on one frame.

    Args:
        encoded: Denoised BT.709-encoded RGB, shape ``(1, 3, H, W)``, on CUDA.
        protector: From :func:`load_protector`.

    Returns:
        latency: P50 / P99 milliseconds.
    """
    times = []
    for i in range(LATENCY_ITERS + 20):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        detect_objects(encoded, protector)
        end.record()
        end.synchronize()
        if i >= 20:
            times.append(start.elapsed_time(end))
    return {"detect_p50_ms": float(np.percentile(times, 50)), "detect_p99_ms": float(np.percentile(times, 99))}


def main() -> None:
    """Score the protector at each threshold on the LOD list and record the run."""
    args = parse_args()
    split_list = SPLITS_DIR / "lod.json"
    entries = manifest.load(split_list)["splits"][args.split]
    image_folder = IMAGE_SETS["lod-raw-dark"][0]
    engine = args.protector.with_suffix(".engine")
    cfg = {
        "protector": str(args.protector), "segmenter": str(args.segmenter), "split": args.split,
        "frames": len(entries), "thresholds": list(THRESHOLDS), "iou": IOU, "max_objects": PROTECT_MAX_OBJECTS,
        "input": "decode -> fast noise estimate -> denoise -> encode (as rmvaes.pipeline); M = detect_objects",
    }
    device = torch.device("cuda")
    with start_run(name=args.name, experiment="protector", config=cfg, runs_dir=args.runs_dir,
                   files={"split": split_list, "protector_engine": engine, "segmenter": args.segmenter}) as run:
        protector = load_protector(args.protector)
        segmenter = load_segmenter(args.segmenter).to(device)
        sample = set(np.linspace(0, len(entries) - 1, OVERLAYS).round().astype(int).tolist())
        (run.path / "overlays").mkdir()
        hits = {t: [] for t in THRESHOLDS}  # per gt box: (class, matched any, matched class, coverage)
        dark = {t: [0.0, 0.0] for t in THRESHOLDS}  # M over dark pixels inside boxes: [sum, count]
        removed = {t: [0.0, 0.0] for t in THRESHOLDS}  # weight mass: [inside M, total]
        latency_frame = None
        with torch.inference_mode():
            for i, entry in enumerate(entries):
                path = args.data_root / image_folder / f"{entry['id']}.png"
                hdr = load_hdr_image(str(path))
                if hdr is None:
                    raise FileNotFoundError(f"讀不到影像：{path}")
                denoised, _noise = _denoise_stage(decode_tensor(hdr.to(device)[None]), None, True)
                encoded = encode_tensor(denoised)
                latency_frame = encoded if latency_frame is None else latency_frame
                weight = extract_dark_weights(encoded, segmenter)[0, 0]
                gt = [(name, box) for name, box in read_voc_boxes(
                    args.data_root / "LOD" / "RAW-dark-Annotations" / f"{entry['id']}.xml") if name in LOD_CLASSES]
                gt_boxes = np.array([box for _n, box in gt]).reshape(-1, 4)
                panels = [overlay(display(encoded), weight, gt)] if i in sample else []
                for threshold in THRESHOLDS:
                    mask, detections = detect_objects(encoded, protector, conf=threshold)
                    mask = mask[0, 0]
                    rows = detections[0][detections[0][:, 4] > threshold].cpu().numpy()
                    iou = box_iou(gt_boxes, rows[:, :4])
                    lod = np.array([map_class_name(protector.names[int(c)]) for c in rows[:, 5]])
                    for g, (name, (x1, y1, x2, y2)) in enumerate(gt):
                        inside = (slice(int(y1), int(np.ceil(y2))), slice(int(x1), int(np.ceil(x2))))
                        coverage = float(mask[inside].mean()) if mask[inside].numel() else 0.0
                        matched = bool((iou[g] >= IOU).any()) if iou.size else False
                        matched_class = bool(((iou[g] >= IOU) & (lod == name)).any()) if iou.size else False
                        hits[threshold].append((name, matched, matched_class, coverage))
                        dark_box = weight[inside] > 0.5
                        dark[threshold][0] += float(mask[inside][dark_box].sum())
                        dark[threshold][1] += float(dark_box.sum())
                    removed[threshold][0] += float((weight * mask).sum())
                    removed[threshold][1] += float(weight.sum())
                    if panels:
                        panels.append(overlay(display(encoded), weight * (1 - mask), gt))
                if panels:
                    row = np.hstack(panels)
                    width = panels[0].shape[1]
                    for j, label in enumerate(["W", *[f"W' conf>{t}" for t in THRESHOLDS]]):
                        cv2.putText(row, label, (j * width + 12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
                    cv2.imwrite(str(run.path / "overlays" / f"{entry['id']}.jpg"),
                                cv2.resize(row, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA))
            latency = measure_latency(latency_frame, protector)

        overall: dict[str, float] = dict(latency)
        per_class: dict[str, dict[str, float]] = {}
        for threshold, rows in hits.items():
            key = f"conf{threshold}"
            overall[f"{key}_recall"] = float(np.mean([r[1] for r in rows]))
            overall[f"{key}_class_recall"] = float(np.mean([r[2] for r in rows]))
            overall[f"{key}_coverage"] = float(np.mean([r[3] for r in rows]))
            overall[f"{key}_dark_coverage"] = dark[threshold][0] / max(dark[threshold][1], 1)
            overall[f"{key}_weight_removed"] = removed[threshold][0] / max(removed[threshold][1], 1e-9)
            for name in LOD_CLASSES:
                mine = [r for r in rows if r[0] == name]
                if mine:
                    stats = per_class.setdefault(name, {"boxes": len(mine)})
                    stats[f"{key}_recall"] = float(np.mean([r[1] for r in mine]))
                    stats[f"{key}_coverage"] = float(np.mean([r[3] for r in mine]))
        run.log_metrics(f"lod-{args.split}", overall=overall, per_class=per_class)

        print(f"LOD {args.split} {len(entries)} 張、{len(hits[THRESHOLDS[0]])} 個標註框")
        print(f"{'門檻':<10}{'召回':>8}{'同類召回':>10}{'框覆蓋':>8}{'暗物體覆蓋':>11}{'扣掉的權重':>11}")
        for threshold in THRESHOLDS:
            key = f"conf{threshold}"
            print(f"{threshold:<10}{overall[key + '_recall']:>8.3f}{overall[key + '_class_recall']:>10.3f}"
                  f"{overall[key + '_coverage']:>8.3f}{overall[key + '_dark_coverage']:>11.3f}"
                  f"{overall[key + '_weight_removed']:>11.3f}")
        print(f"延遲：detect_objects P50 {latency['detect_p50_ms']:.2f} / P99 {latency['detect_p99_ms']:.2f} ms")
        print(f"疊圖在 {run.path / 'overlays'}")


if __name__ == "__main__":
    main()
