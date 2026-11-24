"""Detection metrics (mAP, precision, recall, F1) and latency percentiles.

These are pure functions, independent of the GPU, and are covered by
``tests/test_metrics.py``.

mAP uses 101-point interpolation. Precision, recall, and F1 are class means
at IoU 0.5, taken at the confidence that maximizes mean F1. Score detections
from a low confidence (e.g. 0.001) so the precision-recall curve is complete.
"""

from __future__ import annotations

from typing import Any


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
        records: Image records.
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
        records: Image records with ``id`` and ``gt``. Ground truth is normalized.
            Predictions used for scoring live under ``prediction_key`` and are in pixels.
        prediction_key: Record field holding the scored predictions of one method.
        size_key: Record field holding that method's image ``(width, height)``.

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


def count_matches(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> int:
    """Count ground-truth boxes found by a prediction of the same class.

    Predictions are taken highest confidence first; each ground-truth box can
    be matched once. Useful for per-image "found x of y" comparisons.

    Args:
        ground_truth: Boxes with ``cls`` and pixel ``xyxy``.
        predictions: Boxes with ``cls``, ``conf``, and pixel ``xyxy``.
        iou_threshold: Minimum IoU for a match. Default 0.5, as in mAP50.

    Returns:
        found: Number of matched ground-truth boxes.
    """
    used = [False] * len(ground_truth)
    found = 0
    for box in sorted(predictions, key=lambda item: float(item.get("conf", 0.0)), reverse=True):
        best_iou = 0.0
        best_index = -1
        for index, truth in enumerate(ground_truth):
            if used[index] or truth["cls"] != box["cls"]:
                continue
            overlap = box_iou(box["xyxy"], truth["xyxy"])
            if overlap > best_iou:
                best_iou = overlap
                best_index = index
        if best_index >= 0 and best_iou >= iou_threshold:
            used[best_index] = True
            found += 1
    return found


def percentile(values: list[float], fraction: float) -> float:
    """Return a linear-interpolated percentile.

    Args:
        values: Samples, e.g. times in milliseconds.
        fraction: Position from ``0`` to ``1``.

    Returns:
        value: The percentile. ``0`` when ``values`` is empty.
    """
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
