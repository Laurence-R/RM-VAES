"""Export a LOD test-set manifest for the comparison page.

Pairs ``lod_images/ldr-dark`` with ``lod_images/raw-dark`` by filename stem.
Missing folders, ``rgb-dark.pt``, ``ours.pt``, the dark-region segmenter, or unpaired
files stop the export before any manifest is written. The fixture is left
untouched either way.

    uv run python showcase/export_lod.py --limit 4
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from showcase.lod_common import (
    IMAGE_EXTENSIONS,
    LEFT_TITLE,
    NO_MAP_NOTE,
    OURS_WEIGHTS,
    OUTPUT_DIR,
    OUTPUT_MANIFEST,
    RGB_DARK_WEIGHTS,
    RIGHT_TITLE,
    SEGMENTER_WEIGHTS,
    load_config,
    map_class_name,
    resolve_repo_path,
)
from showcase.sci_pp import WEIGHTS as SCI_WEIGHTS

DEFAULT_LIMIT = 4
ProgressCallback = Callable[[int, int, str], None]
MAP_CONFIDENCE = 0.001
MAP_NOTE = (
    "mAP 為 101 點插值。Precision、Recall、F1 為各類別平均，IoU 0.5，"
    "取 F1 最高的信心。計分信心從 0.001 起，頁面顯示仍用設定閾值。"
)
_LEADING_NUMBER = re.compile(r"^(\d+)")


def pair_key(path: Path) -> str:
    """Return the leading image number, or the full stem when there is none.

    Roboflow names look like ``1032_JPG.rf.<hash>.jpg``. The HDR file for that
    image is ``1032.png``, so pairing uses the leading number.

    Args:
        path: Image path in ``ldr-dark`` or ``raw-dark``.

    Returns:
        key: Leading digits, or ``path.stem`` when the name does not start with digits.
    """
    match = _LEADING_NUMBER.match(path.stem)
    if match is None:
        return path.stem
    return match.group(1)


def _sorted_keys(keys: set[str]) -> list[str]:
    """Sort numeric pair keys in numeric order.

    Args:
        keys: Pair keys.

    Returns:
        ordered: Digits first, compared as integers, then any other keys.
    """
    def sort_key(value: str) -> tuple[int, int | str]:
        if value.isdigit():
            return (0, int(value))
        return (1, value)

    return sorted(keys, key=sort_key)


def index_images(folder: Path) -> tuple[dict[str, Path], list[str]]:
    """Index direct image files by their leading number.

    Args:
        folder: ``ldr-dark`` or ``raw-dark``.

    Returns:
        indexed: Pair-key to path mapping.
        problems: Duplicate-number messages. Empty when the folder is consistent.
    """
    indexed: dict[str, Path] = {}
    problems: list[str] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = pair_key(path)
        previous = indexed.get(key)
        if previous is not None:
            problems.append(f"編號重複：{previous} 與 {path}")
            continue
        indexed[key] = path
    return indexed, problems


def collect_problems(config: dict[str, Any]) -> list[str]:
    """Check the two configured paths and the dark-region segmenter.

    Args:
        config: Parsed ``lod_config.json``.

    Returns:
        problems: Human-readable reasons to skip the export. Empty when ready.
    """
    problems: list[str] = []
    lod_images = resolve_repo_path(str(config["lod_images"]))
    weights = resolve_repo_path(str(config["detector_weights"]))
    required_dirs = {
        "ldr-dark": lod_images / "ldr-dark",
        "raw-dark": lod_images / "raw-dark",
    }
    for name, path in required_dirs.items():
        if not path.is_dir():
            problems.append(f"缺少資料夾：{path}（{name}）")

    for filename in (RGB_DARK_WEIGHTS, OURS_WEIGHTS):
        path = weights / filename
        if not path.is_file():
            problems.append(f"缺少權重：{path}")

    if not SEGMENTER_WEIGHTS.is_file():
        problems.append(f"缺少暗區分割權重：{SEGMENTER_WEIGHTS}")
    if not SCI_WEIGHTS.is_file():
        problems.append(f"缺少 SCI++ 權重：{SCI_WEIGHTS}")
    return problems


def pair_folders(
    ldr_dir: Path,
    raw_dir: Path,
) -> tuple[list[tuple[str, Path, Path]], list[str]]:
    """Pair LDR and RAW images that share a leading number.

    Args:
        ldr_dir: ``ldr-dark`` directory.
        raw_dir: ``raw-dark`` directory.

    Returns:
        pairs: ``(number, ldr_path, raw_path)`` sorted by that number.
        problems: Unpaired files and duplicate numbers. Empty when every number matches.
    """
    ldr_index, problems = index_images(ldr_dir)
    raw_index, raw_problems = index_images(raw_dir)
    problems.extend(raw_problems)

    only_ldr = _sorted_keys(set(ldr_index) - set(raw_index))
    only_raw = _sorted_keys(set(raw_index) - set(ldr_index))
    for key in only_ldr:
        problems.append(f"只有 ldr-dark：{ldr_index[key]}")
    for key in only_raw:
        problems.append(f"只有 raw-dark：{raw_index[key]}")

    pairs = [
        (key, ldr_index[key], raw_index[key])
        for key in _sorted_keys(set(ldr_index) & set(raw_index))
    ]
    if not pairs and not problems:
        problems.append(f"資料夾裡沒有可配對的影像：{ldr_dir}")
    return pairs, problems


def print_skip(problems: list[str]) -> None:
    """Print why the export stopped, without writing a manifest.

    Args:
        problems: Reasons collected before inference.
    """
    print("尚未匯出，頁面會繼續使用內建範例。")
    for problem in problems:
        print(problem)


def predictions_for(
    model: Any,
    source: Path,
    conf: float,
    device: str,
    map_names: bool = True,
) -> list[dict[str, Any]]:
    """Run one detector and convert boxes to manifest records.

    Args:
        model: Ultralytics YOLO model.
        source: Image file.
        conf: Confidence threshold.
        device: Ultralytics device string.
        map_names: Rename COCO classes onto the LOD label set. The ROD page
            leaves this off so a stock detector keeps its own class names.

    Returns:
        predictions: Class, confidence, and ``xyxy`` in that image's pixels.
    """
    results = model.predict(str(source), conf=conf, device=device, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []

    names = model.names
    xyxy = boxes.xyxy.detach().cpu().numpy()
    scores = boxes.conf.detach().cpu().numpy()
    class_ids = boxes.cls.detach().cpu().numpy().astype(int)
    records: list[dict[str, Any]] = []
    for index in range(len(xyxy)):
        raw_name = names[int(class_ids[index])] if isinstance(names, dict) else names[int(class_ids[index])]
        class_name = map_class_name(str(raw_name)) if map_names else str(raw_name)
        records.append(
            {
                "cls": class_name,
                "conf": round(float(scores[index]), 4),
                "xyxy": [round(float(value), 1) for value in xyxy[index]],
            }
        )
    return records


def _mask_display(mask: torch.Tensor) -> Any:
    """Turn the boolean dark mask into a viewable image.

    ``1`` is low light and becomes 255. ``0`` is bright and stays 0.

    Args:
        mask: Mask of shape ``(1, H, W)``.

    Returns:
        bgr: uint8 BGR image of shape ``(H, W, 3)``.
    """
    import cv2
    import torch

    gray = (mask[0] >= 0.5).to(torch.uint8).mul(255).cpu().numpy()
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _tensor_bgr(image: torch.Tensor) -> Any:
    """Convert one RGB or single-channel tensor in ``[0, 1]`` to uint8 BGR.

    Args:
        image: Tensor of shape ``(3, H, W)`` or ``(1, H, W)``.

    Returns:
        bgr: uint8 BGR array of shape ``(H, W, 3)``.
    """
    import cv2
    import torch

    if image.shape[0] == 1:
        gray = image[0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rgb_u8 = image.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    return rgb_u8[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()


def enhance_raw(raw_path: Path, segmenter: Any, device: Any) -> tuple[Any, Any, Any]:
    """Run RM-VAES on one HDR image and keep the two branch previews.

    Timing is a separate pass through ``visualize.py``. The CLAHE preview is
    tone-mapped for the page only. Fusion still uses the untone-mapped CLAHE tensor.

    Args:
        raw_path: Image under ``raw-dark``.
        segmenter: Dark-region YOLO already moved to ``device``.
        device: Torch device.

    Returns:
        images: Final BGR image, display-only CLAHE image, and the dark-mask image.

    Raises:
        RuntimeError: The HDR file could not be read as RGB.
    """
    import torch

    from main_gpu import load_hdr_image, process_batch_show

    hdr = load_hdr_image(str(raw_path))
    if hdr is None:
        raise RuntimeError(f"無法讀取 HDR：{raw_path}")
    batch = hdr.unsqueeze(0).to(device)
    with torch.inference_mode():
        fused, clahe_vis, dark_mask = process_batch_show(batch, segmenter)
    return _tensor_bgr(fused[0]), _tensor_bgr(clahe_vis[0]), _mask_display(dark_mask[0])


def load_class_names(yaml_path: Path) -> list[str]:
    """Read the class list from ``data.yaml`` without changing its order.

    Args:
        yaml_path: Dataset YAML. ``names`` is a list or an id-to-name mapping.

    Returns:
        names: Class names indexed by the YOLO class id.
    """
    import yaml

    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    return [str(name) for name in names]


def read_yolo_gt(label_path: Path, names: list[str]) -> list[dict[str, Any]]:
    """Read one YOLO label file as normalized ``xyxy`` boxes.

    Args:
        label_path: ``labels/{number}.txt``. Missing files yield no boxes.
        names: Class names aligned with the label ids.

    Returns:
        boxes: Ground-truth boxes in 0–1 coordinates, with ``normalized`` set.
    """
    if not label_path.is_file():
        return []
    boxes: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, width, height = (float(value) for value in parts[1:5])
        name = names[class_id] if 0 <= class_id < len(names) else str(class_id)
        boxes.append(
            {
                "cls": map_class_name(name),
                "xyxy": [
                    round(cx - width / 2, 6),
                    round(cy - height / 2, 6),
                    round(cx + width / 2, 6),
                    round(cy + height / 2, 6),
                ],
                "normalized": True,
            }
        )
    return boxes


def box_iou(first: list[float], second: list[float]) -> float:
    """Intersection over union of two ``xyxy`` boxes.

    Args:
        first: First box.
        second: Second box, in the same pixel space.

    Returns:
        iou: Value in ``[0, 1]``.
    """
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_first + area_second - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def average_precision(flags: list[float], ground_truth_count: int) -> float:
    """101-point interpolated average precision from a confidence-sorted match list.

    Args:
        flags: ``1`` for a true positive and ``0`` for a false positive, highest
            confidence first.
        ground_truth_count: Number of ground-truth boxes of this class.

    Returns:
        ap: Average precision in ``[0, 1]``.
    """
    if ground_truth_count <= 0:
        return 0.0
    if not flags:
        return 0.0
    true_positive = 0.0
    precisions: list[float] = []
    recalls: list[float] = []
    for index, flag in enumerate(flags, start=1):
        true_positive += flag
        precisions.append(true_positive / index)
        recalls.append(true_positive / ground_truth_count)
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    score = 0.0
    for step in range(101):
        level = step / 100
        values = [precision for recall, precision in zip(recalls, precisions) if recall >= level]
        score += max(values) if values else 0.0
    return score / 101


def _class_boxes(
    records: list[dict[str, Any]],
    class_name: str,
    prediction_key: str,
    size_key: str,
) -> tuple[dict[str, list[list[float]]], list[tuple[str, float, list[float]]]]:
    """Collect one class of ground truth and predictions in pixel coordinates.

    Args:
        records: Exported image records.
        class_name: Class to keep.
        prediction_key: Scored prediction list on each record.
        size_key: ``(width, height)`` field used to scale normalized ground truth.

    Returns:
        ground_truth: Image id to pixel boxes.
        predictions: ``(image id, confidence, pixel box)`` for this class.
    """
    ground_truth: dict[str, list[list[float]]] = {}
    predictions: list[tuple[str, float, list[float]]] = []
    for record in records:
        width, height = record[size_key]
        image_id = str(record["id"])
        boxes: list[list[float]] = []
        for box in record["gt"]:
            if box["cls"] != class_name:
                continue
            x1, y1, x2, y2 = box["xyxy"]
            boxes.append([x1 * width, y1 * height, x2 * width, y2 * height])
        ground_truth[image_id] = boxes
        for box in record[prediction_key]:
            if box["cls"] != class_name:
                continue
            predictions.append((image_id, float(box["conf"]), list(box["xyxy"])))
    return ground_truth, predictions


def _match_flags(
    ground_truth: dict[str, list[list[float]]],
    predictions: list[tuple[str, float, list[float]]],
    iou_threshold: float,
) -> tuple[list[float], list[float], int]:
    """Match predictions to ground truth at one IoU threshold.

    Args:
        ground_truth: Image id to pixel boxes.
        predictions: ``(image id, confidence, pixel box)``.
        iou_threshold: Minimum IoU counted as a true positive.

    Returns:
        flags: True-positive flags in descending confidence order.
        confidences: Confidence of each flag, in the same order.
        ground_truth_count: Number of ground-truth boxes.
    """
    ground_truth_count = sum(len(boxes) for boxes in ground_truth.values())
    matched = {image_id: [False] * len(boxes) for image_id, boxes in ground_truth.items()}
    flags: list[float] = []
    confidences: list[float] = []
    ordered = sorted(predictions, key=lambda item: item[1], reverse=True)
    for image_id, confidence, box in ordered:
        best_iou = 0.0
        best_index = -1
        for index, gt_box in enumerate(ground_truth.get(image_id, [])):
            if matched[image_id][index]:
                continue
            overlap = box_iou(box, gt_box)
            if overlap > best_iou:
                best_iou = overlap
                best_index = index
        confidences.append(confidence)
        if best_index >= 0 and best_iou >= iou_threshold:
            matched[image_id][best_index] = True
            flags.append(1.0)
        else:
            flags.append(0.0)
    return flags, confidences, ground_truth_count


def _rates_at(
    flags: list[float],
    confidences: list[float],
    ground_truth_count: int,
    threshold: float,
) -> tuple[float, float, float]:
    """Precision, recall, and F1 for predictions at or above one confidence.

    Args:
        flags: True-positive flags, highest confidence first.
        confidences: Confidence of each flag, in the same order.
        ground_truth_count: Number of ground-truth boxes of this class.
        threshold: Minimum confidence kept.

    Returns:
        precision: True positives divided by kept predictions.
        recall: True positives divided by ground-truth boxes.
        f1: Harmonic mean of precision and recall.
    """
    true_positive = 0.0
    kept = 0.0
    for flag, confidence in zip(flags, confidences):
        if confidence < threshold:
            break
        kept += 1.0
        true_positive += flag
    precision = true_positive / kept if kept else 0.0
    recall = true_positive / ground_truth_count if ground_truth_count else 0.0
    if precision + recall == 0.0:
        return precision, recall, 0.0
    return precision, recall, 2.0 * precision * recall / (precision + recall)


def _best_f1_point(
    curves: list[tuple[list[float], list[float], int]],
) -> tuple[float, float, float]:
    """Pick the confidence where the mean class F1 is highest.

    Args:
        curves: One ``(flags, confidences, ground-truth count)`` per class, at IoU 0.5.

    Returns:
        precision: Mean precision over classes at that confidence.
        recall: Mean recall over classes at that confidence.
        f1: Mean F1 over classes at that confidence.
    """
    candidates = {confidence for _flags, confidences, _count in curves for confidence in confidences}
    candidates.add(0.0)
    best_f1 = -1.0
    best = (0.0, 0.0, 0.0)
    for threshold in candidates:
        precisions: list[float] = []
        recalls: list[float] = []
        f1_scores: list[float] = []
        for flags, confidences, ground_truth_count in curves:
            precision, recall, f1 = _rates_at(flags, confidences, ground_truth_count, threshold)
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        mean_f1 = sum(f1_scores) / len(f1_scores)
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best = (
                sum(precisions) / len(precisions),
                sum(recalls) / len(recalls),
                mean_f1,
            )
    return best


def score_detector(
    records: list[dict[str, Any]],
    prediction_key: str,
    size_key: str,
) -> dict[str, float | None]:
    """Score one detector with mAP, precision, recall, and F1.

    Precision, recall, and F1 use IoU 0.5. The confidence is the one that
    maximizes the mean F1 across classes that have ground truth.

    Args:
        records: Exported image records. Ground truth is normalized. Predictions
            used for scoring live under ``prediction_key`` and are in pixels.
        prediction_key: ``pred_left_scored`` or ``pred_right_scored``.
        size_key: ``left_size`` or ``right_size``, as ``(width, height)``.

    Returns:
        scores: ``map50``, ``map50_95``, ``precision``, ``recall``, and ``f1``,
        each in ``[0, 1]``, or all ``None`` when no ground truth exists.
    """
    empty = {key: None for key in ("map50", "map50_95", "precision", "recall", "f1")}
    classes = sorted({box["cls"] for record in records for box in record["gt"]})
    if not classes:
        return empty
    thresholds = [round(0.50 + 0.05 * step, 2) for step in range(10)]
    ap50: list[float] = []
    ap_coco: list[float] = []
    curves: list[tuple[list[float], list[float], int]] = []
    for class_name in classes:
        ground_truth, predictions = _class_boxes(records, class_name, prediction_key, size_key)
        class_scores: list[float] = []
        flags_50: list[float] = []
        confidences_50: list[float] = []
        ground_truth_count = 0
        for threshold in thresholds:
            flags, confidences, ground_truth_count = _match_flags(ground_truth, predictions, threshold)
            class_scores.append(average_precision(flags, ground_truth_count))
            if threshold == 0.50:
                flags_50 = flags
                confidences_50 = confidences
        ap50.append(class_scores[0])
        ap_coco.append(sum(class_scores) / len(class_scores))
        curves.append((flags_50, confidences_50, ground_truth_count))
    precision, recall, f1 = _best_f1_point(curves)
    return {
        "map50": round(sum(ap50) / len(ap50), 4),
        "map50_95": round(sum(ap_coco) / len(ap_coco), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def write_latency_chart(raw_paths: list[Path], segmenter: Any, device: Any) -> dict[str, Any]:
    """Time RM-VAES stages and save the same figure ``visualize.py`` writes.

    The two detectors must not be on the GPU during this pass. ``visualize.py``
    warms up, then records each stage with CUDA events. Load and save stay
    outside those events.

    Args:
        raw_paths: HDR images in chart order.
        segmenter: Dark-region YOLO on ``device``.
        device: CUDA device.

    Returns:
        summary: Count, wall-clock P50 and P99, the chart file name, and per-image resource averages.

    Raises:
        RuntimeError: Timing was requested without a CUDA device.
    """
    import matplotlib

    matplotlib.use("Agg")
    from visualize import E2E_LABEL, STAGE_ORDER, collect_timings, save_charts, stage_percentile

    if device.type != "cuda":
        raise RuntimeError("階段延遲圖使用 CUDA Event，需要 NVIDIA GPU。")
    timings, resources = collect_timings([str(path) for path in raw_paths], segmenter, device)
    chart_path = save_charts(timings, str(OUTPUT_DIR))
    p50 = stage_percentile(timings, 50)
    p99 = stage_percentile(timings, 99)
    per_image_ms = {
        pair_key(Path(timing.name)): round(float(timing.wall_ms), 2)
        for timing in timings
    }
    stages = [
        {
            "name": label,
            "p50_ms": round(float(p50[label]), 2),
            "p99_ms": round(float(p99[label]), 2),
        }
        for label in (E2E_LABEL, *STAGE_ORDER)
    ]
    return {
        "n": len(timings),
        "p50_ms": round(p50[E2E_LABEL], 2),
        "p99_ms": round(p99[E2E_LABEL], 2),
        "stages": stages,
        "chart": Path(chart_path).name,
        "resources": resources,
        "per_image_ms": per_image_ms,
    }


def write_manifest(
    records: list[dict[str, Any]],
    config: dict[str, Any],
    paired_count: int,
    limit: int,
    left_scores: dict[str, float | None],
    right_scores: dict[str, float | None],
    sci_scores: dict[str, float | None],
    fps_sci: float | None,
    latency: dict[str, Any] | None,
) -> None:
    """Write the exported manifest after every pair succeeds.

    Args:
        records: Per-image records already rendered to ``showcase/output``.
        config: Parsed config, used for the confidence threshold.
        paired_count: Number of stem pairs before ``--limit``.
        limit: Export cap.
        left_scores: rgb-dark metrics in ``[0, 1]``.
        right_scores: ours metrics in ``[0, 1]``.
        sci_scores: SCI++ metrics in ``[0, 1]``, from rgb-dark on the restored LDR.
        fps_sci: SCI++ enhancement frames per second, preprocess only.
        latency: This run's preprocessing summary, or ``None``.
    """
    view_keys = (
        "left_in_view",
        "left_det_view",
        "hdr_view",
        "clahe_view",
        "mask_view",
        "fused_view",
        "right_det_view",
        "sci_view",
        "sci_det_view",
    )
    public_records = []
    for record in records:
        public = {
            "id": record["id"],
            "left_image": record["left_image"],
            "right_image": record["right_image"],
            "clahe_image": record.get("clahe_image"),
            "mask_image": record.get("mask_image"),
            "sci_image": record.get("sci_image"),
            "wall_ms": record.get("wall_ms"),
            "sci_ms": record.get("sci_ms"),
            "gt": record["gt"],
            "pred_left": record["pred_left"],
            "pred_right": record["pred_right"],
            "pred_sci": record.get("pred_sci", []),
        }
        for key in view_keys:
            if record.get(key):
                public[key] = record[key]
        public_records.append(public)
    document = {
        "protocol": {
            "dataset": "LOD 測試集",
            "source": "export",
            "left_title": LEFT_TITLE,
            "right_title": RIGHT_TITLE,
            "weights_left": RGB_DARK_WEIGHTS,
            "weights_right": OURS_WEIGHTS,
            "conf": float(config.get("conf", 0.25)),
            "map50_left": left_scores["map50"],
            "map50_right": right_scores["map50"],
            "map50_95_left": left_scores["map50_95"],
            "map50_95_right": right_scores["map50_95"],
            "precision_left": left_scores["precision"],
            "precision_right": right_scores["precision"],
            "recall_left": left_scores["recall"],
            "recall_right": right_scores["recall"],
            "f1_left": left_scores["f1"],
            "f1_right": right_scores["f1"],
            "map50_sci": sci_scores["map50"],
            "map50_95_sci": sci_scores["map50_95"],
            "precision_sci": sci_scores["precision"],
            "recall_sci": sci_scores["recall"],
            "f1_sci": sci_scores["f1"],
            "fps_sci": fps_sci,
            "latency": latency,
            "note": MAP_NOTE if left_scores["map50"] is not None else NO_MAP_NOTE,
            "exported_count": len(records),
            "paired_count": paired_count,
            "limit": limit,
        },
        "images": public_records,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MANIFEST.write_text(
        json.dumps(document, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _report(on_progress: ProgressCallback | None, done: int, total: int, message: str) -> None:
    """Print a step and forward it to the page when a callback is attached.

    Args:
        on_progress: Optional ``(done, total, message)`` callback.
        done: Steps finished so far.
        total: Step count for this run.
        message: Short description of the current step.
    """
    print(message, flush=True)
    if on_progress is not None:
        on_progress(done, total, message)


def export_pairs(
    pairs: list[tuple[str, Path, Path]],
    config: dict[str, Any],
    limit: int,
    on_progress: ProgressCallback | None = None,
) -> None:
    """Run baseline, SCI++, and Ours, then write images plus the manifest.

    Args:
        pairs: Every matched stem. Only the first ``limit`` are exported.
        config: Parsed config.
        limit: Maximum number of pairs to run.
        on_progress: Optional callback for the comparison page. The same message is always printed.
    """
    import cv2
    from ultralytics import YOLO

    from main_gpu import get_device

    from showcase.sci_pp import enhance_bgr, frames_per_second, load_model, warmup, warmup_image

    weights = resolve_repo_path(str(config["detector_weights"]))
    selected = pairs[:limit]
    steps = len(selected) + 2
    print(f"配對 {len(pairs)} 張，依上限 {limit} 匯出前 {len(selected)} 張。")
    _report(on_progress, 0, steps, "載入模型")

    device = get_device()
    predict_device = "cpu" if device.type == "cpu" else str(device)
    rgb_dark = YOLO(str(weights / RGB_DARK_WEIGHTS))
    ours = YOLO(str(weights / OURS_WEIGHTS))
    segmenter = YOLO(str(SEGMENTER_WEIGHTS))
    segmenter.to(device)
    sci_model = load_model(device)
    warmup(sci_model, device)
    conf = float(config.get("conf", 0.25))

    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    lod_images = resolve_repo_path(str(config["lod_images"]))
    label_dir = lod_images / "labels"
    class_names = load_class_names(lod_images / "data.yaml")
    records: list[dict[str, Any]] = []
    sci_times: list[float] = []
    missing_labels = 0
    for index, (stem, ldr_path, raw_path) in enumerate(selected, start=1):
        _report(on_progress, index - 1, steps, f"第 {index} / {len(selected)} 張 {stem}")
        left_dest = image_dir / f"{stem}_ldr{ldr_path.suffix.lower()}"
        right_dest = image_dir / f"{stem}_rmvaes.png"
        sci_dest = image_dir / f"{stem}_sci.png"
        shutil.copyfile(ldr_path, left_dest)
        left_bgr = cv2.imread(str(left_dest), cv2.IMREAD_UNCHANGED)
        if left_bgr is None:
            raise RuntimeError(f"無法讀取 LDR：{left_dest}")
        if index == 1:
            warmup_image(sci_model, left_bgr, device)
        sci_bgr, sci_ms = enhance_bgr(sci_model, left_bgr, device)
        sci_times.append(sci_ms)
        right_bgr, clahe_bgr, mask_bgr = enhance_raw(raw_path, segmenter, device)
        clahe_dest = image_dir / f"{stem}_clahe.png"
        mask_dest = image_dir / f"{stem}_mask.png"
        cv2.imwrite(str(right_dest), right_bgr)
        cv2.imwrite(str(clahe_dest), clahe_bgr)
        cv2.imwrite(str(mask_dest), mask_bgr)
        cv2.imwrite(str(sci_dest), sci_bgr)
        label_path = label_dir / f"{stem}.txt"
        if not label_path.is_file():
            missing_labels += 1
        left_predictions = predictions_for(rgb_dark, left_dest, MAP_CONFIDENCE, predict_device)
        sci_predictions = predictions_for(rgb_dark, sci_dest, MAP_CONFIDENCE, predict_device)
        right_predictions = predictions_for(ours, right_dest, MAP_CONFIDENCE, predict_device)
        records.append(
            {
                "id": stem,
                "left_image": left_dest.relative_to(OUTPUT_DIR).as_posix(),
                "right_image": right_dest.relative_to(OUTPUT_DIR).as_posix(),
                "clahe_image": clahe_dest.relative_to(OUTPUT_DIR).as_posix(),
                "mask_image": mask_dest.relative_to(OUTPUT_DIR).as_posix(),
                "sci_image": sci_dest.relative_to(OUTPUT_DIR).as_posix(),
                "sci_ms": round(float(sci_ms), 2),
                "left_size": (int(left_bgr.shape[1]), int(left_bgr.shape[0])),
                "right_size": (int(right_bgr.shape[1]), int(right_bgr.shape[0])),
                "sci_size": (int(sci_bgr.shape[1]), int(sci_bgr.shape[0])),
                "gt": read_yolo_gt(label_path, class_names),
                "pred_left_scored": left_predictions,
                "pred_sci_scored": sci_predictions,
                "pred_right_scored": right_predictions,
                "pred_left": [box for box in left_predictions if box["conf"] >= conf],
                "pred_sci": [box for box in sci_predictions if box["conf"] >= conf],
                "pred_right": [box for box in right_predictions if box["conf"] >= conf],
            }
        )
    if missing_labels:
        print(f"有 {missing_labels} 張找不到對應的標註。")
    _report(on_progress, len(selected), steps, "計算指標")
    left_scores = score_detector(records, "pred_left_scored", "left_size")
    sci_scores = score_detector(records, "pred_sci_scored", "sci_size")
    right_scores = score_detector(records, "pred_right_scored", "right_size")
    fps_sci = frames_per_second(sci_times)
    del rgb_dark, ours, sci_model
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()
    print("開始以 visualize.py 的方式計時各階段。", flush=True)
    _report(on_progress, len(selected) + 1, steps, "計時各階段")
    latency = write_latency_chart([raw_path for _stem, _ldr, raw_path in selected], segmenter, device)
    per_image_ms = latency.pop("per_image_ms", {})
    for record in records:
        record["wall_ms"] = per_image_ms.get(record["id"])
    from showcase.lod_app import write_lod_page_views

    raw_for_id = {stem: raw_path for stem, _ldr_path, raw_path in selected}
    for record in records:
        record.update(write_lod_page_views(record, OUTPUT_DIR, raw_for_id.get(record["id"])))
    print(
        f"mAP50 {left_scores['map50']} / {sci_scores['map50']} / {right_scores['map50']}  "
        f"mAP50-95 {left_scores['map50_95']} / {sci_scores['map50_95']} / {right_scores['map50_95']}"
    )
    print(
        f"Precision {left_scores['precision']} / {sci_scores['precision']} / {right_scores['precision']}  "
        f"Recall {left_scores['recall']} / {sci_scores['recall']} / {right_scores['recall']}  "
        f"F1 {left_scores['f1']} / {sci_scores['f1']} / {right_scores['f1']}"
    )
    print(f"前處理 P50 {latency['p50_ms']} ms  P99 {latency['p99_ms']} ms  SCI++ FPS {fps_sci}")
    write_manifest(
        records,
        config,
        paired_count=len(pairs),
        limit=limit,
        left_scores=left_scores,
        right_scores=right_scores,
        sci_scores=sci_scores,
        fps_sci=fps_sci,
        latency=latency,
    )
    print(f"已寫入 {OUTPUT_MANIFEST}")
    _report(on_progress, steps, steps, f"完成，共 {len(records)} 張")


def run(limit: int, on_progress: ProgressCallback | None = None) -> int:
    """Export when the test set and weights are ready.

    Args:
        limit: Maximum number of paired images to process.
        on_progress: Optional callback for the comparison page.

    Returns:
        code: ``0`` when the export is written or safely skipped, ``2`` for a bad limit.
    """
    if limit < 1:
        print("--limit 必須是正整數。")
        _report(on_progress, 0, 1, "張數必須是正整數。")
        return 2

    config = load_config()
    problems = collect_problems(config)
    if problems:
        print_skip(problems)
        _report(on_progress, 0, 1, "無法開始：" + "；".join(problems))
        return 0

    lod_images = resolve_repo_path(str(config["lod_images"]))
    pairs, pair_problems = pair_folders(lod_images / "ldr-dark", lod_images / "raw-dark")
    if pair_problems:
        print_skip(pair_problems)
        _report(on_progress, 0, 1, "無法開始：" + "；".join(pair_problems))
        return 0

    export_pairs(pairs, config, limit, on_progress=on_progress)
    return 0


def main() -> None:
    """Parse arguments and exit with the export status."""
    parser = argparse.ArgumentParser(description="匯出 LOD 測試集比較 manifest")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="最多匯出的配對張數")
    args = parser.parse_args()
    sys.exit(run(args.limit))


if __name__ == "__main__":
    main()
