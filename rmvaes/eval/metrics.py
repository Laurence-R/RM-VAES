"""Detection metrics (mAP, precision, recall, F1) and latency percentiles.

These are pure functions, independent of the GPU, and are covered by
``tests/test_metrics.py``.

mAP uses 101-point interpolation. Precision, recall, and F1 are class means
at IoU 0.5, taken at the confidence that maximizes mean F1. Score detections
from a low confidence (e.g. 0.001) so the precision-recall curve is complete.

``rates_at_confidence`` reads precision, recall, and F1 at one fixed confidence
from per-class curves (such as the ones Ultralytics keeps), so that detectors
are compared at the same operating point (#85).

``score_detector`` is the original pure-Python scorer. ``build_match_table`` and
``score_table`` are the vectorized version used by experiments: they add ignore
regions and follow pycocotools, and ``bootstrap_map`` resamples them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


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


# --- Vectorized evaluation with ignore regions -------------------------------
#
# The functions below follow the COCO evaluation rules (pycocotools) so they can
# be checked against it: greedy matching by score within each image and class,
# 101-point interpolated AP, IoU thresholds 0.50:0.05:0.95. Ignore regions act
# like COCO "crowd" boxes for every scored class: a prediction that matches no
# real box but covers an ignore region (intersection over the prediction's own
# area >= the IoU threshold) is neither a true nor a false positive.

IOU_THRESHOLDS = np.linspace(0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1, endpoint=True)
"""Same floats as pycocotools ``Params.iouThrs``."""

RECALL_LEVELS = np.linspace(0.0, 1.0, int(np.round((1.0 - 0.0) / 0.01)) + 1, endpoint=True)
"""Same floats as pycocotools ``Params.recThrs``."""

TRUE_POSITIVE, FALSE_POSITIVE, IGNORED = 1, 0, -1


def _intersections(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pairwise intersection areas of two ``xyxy`` box arrays.

    Args:
        first: Array of shape ``(N, 4)``.
        second: Array of shape ``(M, 4)``.

    Returns:
        areas: Array of shape ``(N, M)``.
    """
    width = np.minimum(first[:, None, 2], second[None, :, 2]) - np.maximum(first[:, None, 0], second[None, :, 0])
    height = np.minimum(first[:, None, 3], second[None, :, 3]) - np.maximum(first[:, None, 1], second[None, :, 1])
    return np.clip(width, 0.0, None) * np.clip(height, 0.0, None)


def _areas(boxes: np.ndarray) -> np.ndarray:
    """Areas of ``xyxy`` boxes.

    Args:
        boxes: Array of shape ``(N, 4)``.

    Returns:
        areas: Array of shape ``(N,)``.
    """
    return np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)


def iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union.

    Args:
        first: ``xyxy`` boxes, shape ``(N, 4)``.
        second: ``xyxy`` boxes, shape ``(M, 4)``.

    Returns:
        iou: Array of shape ``(N, M)`` in ``[0, 1]``; 0 where the union is empty.
    """
    inter = _intersections(first, second)
    union = _areas(first)[:, None] + _areas(second)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def coverage_matrix(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Share of each box that lies inside each region (intersection over the box's area).

    Args:
        boxes: ``xyxy`` boxes, shape ``(N, 4)``.
        regions: ``xyxy`` regions, shape ``(M, 4)``.

    Returns:
        coverage: Array of shape ``(N, M)`` in ``[0, 1]``; 0 for empty boxes.
    """
    inter = _intersections(boxes, regions)
    area = _areas(boxes)[:, None]
    return np.divide(inter, area, out=np.zeros_like(inter), where=area > 0)


def match_image(
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    ignore_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    pred_scores: np.ndarray,
    thresholds: np.ndarray = IOU_THRESHOLDS,
) -> np.ndarray:
    """Label every prediction of one image as true positive, false positive, or ignored.

    Within each class, predictions are taken highest score first (ties keep
    their input order) and each takes the unmatched real box with the highest
    IoU, if that IoU reaches the threshold.

    Args:
        gt_boxes: Real boxes, ``xyxy`` pixels, shape ``(G, 4)``.
        gt_labels: Integer class of each real box, shape ``(G,)``.
        ignore_boxes: Ignore regions, ``xyxy`` pixels, shape ``(R, 4)``. They apply to every class.
        pred_boxes: Predicted boxes, ``xyxy`` pixels, shape ``(P, 4)``.
        pred_labels: Integer class of each prediction, shape ``(P,)``.
        pred_scores: Confidence of each prediction, shape ``(P,)``.
        thresholds: IoU thresholds, shape ``(T,)``.

    Returns:
        outcome: int8 array of shape ``(P, T)`` holding ``TRUE_POSITIVE``,
        ``FALSE_POSITIVE``, or ``IGNORED``, in the input prediction order.
    """
    count = len(pred_boxes)
    outcome = np.full((count, len(thresholds)), FALSE_POSITIVE, dtype=np.int8)
    if count == 0:
        return outcome
    if len(ignore_boxes):
        covered = coverage_matrix(pred_boxes, ignore_boxes).max(axis=1)
    else:
        covered = np.zeros(count)
    for label in np.unique(pred_labels):
        rows = np.flatnonzero(pred_labels == label)
        rows = rows[np.argsort(-pred_scores[rows], kind="mergesort")]
        columns = np.flatnonzero(gt_labels == label)
        ious = iou_matrix(pred_boxes[rows], gt_boxes[columns]) if len(columns) else np.zeros((len(rows), 0))
        best = ious.max(axis=1) if len(columns) else np.zeros(len(rows))
        for index, threshold in enumerate(thresholds):
            taken = np.zeros(len(columns), dtype=bool)
            hit = np.zeros(len(rows), dtype=bool)
            for row in np.flatnonzero(best >= threshold):
                candidates = np.where(taken, -1.0, ious[row])
                column = int(np.argmax(candidates))
                if candidates[column] >= threshold:
                    taken[column] = True
                    hit[row] = True
            labels = np.where(covered[rows] >= threshold, IGNORED, FALSE_POSITIVE)
            outcome[rows, index] = np.where(hit, TRUE_POSITIVE, labels)
    return outcome


@dataclass(frozen=True)
class MatchTable:
    """Matched predictions of a whole image set, ready to be scored many times.

    Attributes:
        classes: Scored class names; labels index into this tuple.
        image: Image index of each prediction.
        label: Class index of each prediction.
        score: Confidence of each prediction.
        outcome: ``(P, T)`` outcomes from :func:`match_image`.
        gt_counts: ``(images, classes)`` number of real boxes.
        order: Per class, prediction indices in the order pycocotools accumulates them.
        ap_length: Per class, how many leading entries of ``order`` can change AP.
            Everything after the last true positive (at any IoU threshold) only adds
            false positives at a recall already reached, which never raises the
            interpolated precision. Resampling weights do not change this.
        hits: Per class, ``(T, ap_length)`` true-positive flags in ``order``, one
            contiguous row per IoU threshold, so repeated scoring reads memory linearly.
        misses: Per class, the matching false-positive flags.
    """

    classes: tuple[str, ...]
    image: np.ndarray
    label: np.ndarray
    score: np.ndarray
    outcome: np.ndarray
    gt_counts: np.ndarray
    order: tuple[np.ndarray, ...]
    ap_length: tuple[int, ...]
    hits: tuple[np.ndarray, ...]
    misses: tuple[np.ndarray, ...]


def build_match_table(images: Sequence[Mapping[str, Any]], classes: Sequence[str]) -> MatchTable:
    """Match every image once.

    Args:
        images: One mapping per image with ``gt`` (list of ``(class, xyxy)``),
            ``ignore`` (list of ``xyxy``), and ``pred`` (list of ``(class, score, xyxy)``).
            Predictions of classes outside ``classes`` are dropped.
        classes: Scored class names.

    Returns:
        table: See :class:`MatchTable`.

    Raises:
        ValueError: A real box has a class outside ``classes``.
    """
    index = {name: i for i, name in enumerate(classes)}
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    gt_counts = np.zeros((len(images), len(classes)), dtype=np.int64)
    for number, item in enumerate(images):
        unknown = {name for name, _ in item["gt"] if name not in index}
        if unknown:
            raise ValueError(f"第 {number} 張影像有未計分的類別：{sorted(unknown)}")
        gt_labels = np.array([index[name] for name, _ in item["gt"]], dtype=np.int64)
        gt_boxes = np.array([box for _, box in item["gt"]], dtype=np.float64).reshape(-1, 4)
        np.add.at(gt_counts[number], gt_labels, 1)
        kept = [(index[name], float(score), box) for name, score, box in item["pred"] if name in index]
        labels = np.array([k[0] for k in kept], dtype=np.int64)
        scores = np.array([k[1] for k in kept], dtype=np.float64)
        boxes = np.array([k[2] for k in kept], dtype=np.float64).reshape(-1, 4)
        ignore = np.array(item["ignore"], dtype=np.float64).reshape(-1, 4)
        outcome = match_image(gt_boxes, gt_labels, ignore, boxes, labels, scores)
        # pycocotools concatenates each image's predictions sorted by score.
        local = np.argsort(-scores, kind="mergesort")
        parts.append((np.full(len(kept), number, dtype=np.int64), labels[local], scores[local], outcome[local]))
    if parts:
        image = np.concatenate([p[0] for p in parts])
        label = np.concatenate([p[1] for p in parts])
        score = np.concatenate([p[2] for p in parts])
        outcome = np.concatenate([p[3] for p in parts])
    else:
        image = np.zeros(0, dtype=np.int64)
        label = np.zeros(0, dtype=np.int64)
        score = np.zeros(0)
        outcome = np.zeros((0, len(IOU_THRESHOLDS)), dtype=np.int8)
    order, ap_length, hits, misses = [], [], [], []
    for class_index in range(len(classes)):
        rows = np.flatnonzero(label == class_index)
        rows = rows[np.argsort(-score[rows], kind="mergesort")]
        found = np.flatnonzero((outcome[rows] == TRUE_POSITIVE).any(axis=1))
        length = int(found[-1]) + 1 if len(found) else 0
        useful = outcome[rows[:length]].T
        order.append(rows)
        ap_length.append(length)
        hits.append(np.ascontiguousarray(useful == TRUE_POSITIVE))
        misses.append(np.ascontiguousarray(useful == FALSE_POSITIVE))
    return MatchTable(
        tuple(classes), image, label, score, outcome, gt_counts,
        tuple(order), tuple(ap_length), tuple(hits), tuple(misses),
    )


def _interpolated_ap(true_pos: np.ndarray, false_pos: np.ndarray, positives: float) -> float:
    """101-point AP at one IoU threshold, as pycocotools computes it.

    Args:
        true_pos: Cumulative true positives, shape ``(P,)``.
        false_pos: Cumulative false positives, shape ``(P,)``.
        positives: Number (or weighted number) of real boxes.

    Returns:
        ap: Average precision in ``[0, 1]``.
    """
    if len(true_pos) == 0:
        return 0.0
    recall = true_pos / positives
    precision = true_pos / (true_pos + false_pos + np.spacing(1))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(recall, RECALL_LEVELS, side="left")
    return float(precision[positions[positions < len(recall)]].sum() / len(RECALL_LEVELS))


def _cumulative_at(cumulative: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Read a cumulative sum after ``counts`` items, with 0 for zero items.

    Args:
        cumulative: Cumulative sums, shape ``(P,)``.
        counts: Number of leading items, shape ``(K,)``.

    Returns:
        values: Array of shape ``(K,)``.
    """
    if len(cumulative) == 0:
        return np.zeros(len(counts))
    return np.where(counts > 0, cumulative[np.maximum(counts - 1, 0)], 0.0)


def score_table(
    table: MatchTable,
    image_weights: np.ndarray | None = None,
    with_f1: bool = True,
) -> dict[str, Any]:
    """Score a matched image set.

    Classes without real boxes are left out of every mean. Precision, recall,
    and F1 use IoU 0.5 at the confidence that maximizes the mean class F1; on
    ties the highest confidence wins. Ignored predictions count nowhere.

    Args:
        table: Output of :func:`build_match_table`.
        image_weights: How many times each image counts, for bootstrap
            resampling. All ones when ``None``.
        with_f1: Also compute precision, recall, and F1 (slower).

    Returns:
        scores: ``overall`` with ``map50``, ``map50_95`` (and ``precision``,
        ``recall``, ``f1``, ``conf``), and ``per_class`` with ``gt``, ``ap50``,
        ``ap50_95`` (and ``precision``, ``recall``, ``f1``). Overall values are
        ``None`` when no class has real boxes.
    """
    if image_weights is None:
        weights = np.ones(len(table.gt_counts))
    else:
        weights = np.asarray(image_weights, dtype=np.float64)
    positives = (table.gt_counts * weights[:, None]).sum(axis=0)
    pred_weight = weights[table.image]
    per_class: dict[str, dict[str, float]] = {}
    curves: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for class_index, name in enumerate(table.classes):
        if positives[class_index] <= 0:
            continue
        rows = table.order[class_index]
        weight = pred_weight[rows[: table.ap_length[class_index]]]
        ap = np.array(
            [
                _interpolated_ap(
                    np.cumsum(weight * hit), np.cumsum(weight * miss), float(positives[class_index])
                )
                for hit, miss in zip(table.hits[class_index], table.misses[class_index])
            ]
        )
        per_class[name] = {"gt": float(positives[class_index]), "ap50": float(ap[0]), "ap50_95": float(ap.mean())}
        if with_f1:
            outcome = table.outcome[rows]
            weight = pred_weight[rows]
            kept = outcome[:, 0] != IGNORED
            curves.append(
                (
                    table.score[rows][kept],
                    np.cumsum((outcome[kept, 0] == TRUE_POSITIVE) * weight[kept]),
                    np.cumsum(weight[kept]),
                    float(positives[class_index]),
                )
            )
    if not per_class:
        keys = ("map50", "map50_95") + (("precision", "recall", "f1", "conf") if with_f1 else ())
        return {"overall": {key: None for key in keys}, "per_class": {}}
    overall: dict[str, float | None] = {
        "map50": float(np.mean([c["ap50"] for c in per_class.values()])),
        "map50_95": float(np.mean([c["ap50_95"] for c in per_class.values()])),
    }
    if with_f1:
        candidates = np.unique(np.concatenate([np.zeros(1)] + [c[0] for c in curves]))[::-1]
        precisions, recalls = [], []
        for scores, true_pos, kept_count, total in curves:
            counts = np.searchsorted(-scores, -candidates, side="right")
            tp_at = _cumulative_at(true_pos, counts)
            kept_at = _cumulative_at(kept_count, counts)
            precisions.append(np.divide(tp_at, kept_at, out=np.zeros_like(tp_at), where=kept_at > 0))
            recalls.append(tp_at / total)
        precision = np.array(precisions)
        recall = np.array(recalls)
        denominator = precision + recall
        f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(precision), where=denominator > 0)
        best = int(np.argmax(f1.mean(axis=0)))
        overall.update(
            precision=float(precision[:, best].mean()),
            recall=float(recall[:, best].mean()),
            f1=float(f1[:, best].mean()),
            conf=float(candidates[best]),
        )
        for row, name in enumerate(per_class):
            per_class[name].update(
                precision=float(precision[row, best]),
                recall=float(recall[row, best]),
                f1=float(f1[row, best]),
            )
    return {"overall": overall, "per_class": per_class}


def _score_draws(tables: Mapping[str, MatchTable], weights: np.ndarray) -> dict[str, np.ndarray]:
    """Score every table under each row of image weights.

    Args:
        tables: Method name to table.
        weights: Array of shape ``(draws, images)``.

    Returns:
        samples: Method name to array of shape ``(draws, 2)``.
    """
    samples = {name: np.full((len(weights), 2), np.nan) for name in tables}
    for draw, row in enumerate(weights):
        for name, table in tables.items():
            overall = score_table(table, row, with_f1=False)["overall"]
            if overall["map50"] is not None:
                samples[name][draw] = (overall["map50"], overall["map50_95"])
    return samples


def block_weights(groups: Sequence[Any], draws: int, seed: int = 0) -> np.ndarray:
    """Image weights of a block bootstrap.

    Each draw picks as many groups as there are, with replacement, and every
    image counts as often as its group was picked.

    Args:
        groups: Group of each image.
        draws: Number of resamples.
        seed: Random seed.

    Returns:
        weights: Array of shape ``(draws, images)``.
    """
    names, inverse = np.unique(np.array([str(g) for g in groups]), return_inverse=True)
    rng = np.random.default_rng(seed)
    picked = np.stack(
        [np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(draws)]
    )
    return picked[:, inverse].astype(np.float64)


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of one statistic.

    For a difference between two methods, subtract their samples draw by draw
    before calling this, so the interval stays paired. NaN draws are left out.

    Args:
        samples: One value per draw.
        level: Coverage, for example 0.95.

    Returns:
        low: Lower end.
        high: Upper end.

    Raises:
        ValueError: No draw has a value, or ``level`` is outside ``(0, 1)``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level 必須在 0 和 1 之間，收到 {level}")
    values = np.asarray(samples, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        raise ValueError("沒有任何一次重抽有分數")
    low, high = np.quantile(values, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(low), float(high)


def bootstrap_map(
    tables: Mapping[str, MatchTable],
    groups: Sequence[Any],
    draws: int = 1000,
    seed: int = 0,
    workers: int = 1,
) -> dict[str, np.ndarray]:
    """Paired block bootstrap of mAP50 and mAP50-95.

    Each draw resamples whole groups (for example stretches of consecutive
    frames) with replacement and scores every table with the same weights, so
    differences between methods are paired. All draws are generated up front,
    so the result does not depend on ``workers``.

    Args:
        tables: Method name to table. All tables must cover the same images in the same order.
        groups: Group of each image.
        draws: Number of resamples.
        seed: Random seed.
        workers: Processes to spread the draws over. Callers using more than one
            must run under ``if __name__ == "__main__":`` on Windows.

    Returns:
        samples: Method name to array of shape ``(draws, 2)`` holding
        ``map50`` and ``map50_95``. Draws where no class has real boxes are NaN.

    Raises:
        ValueError: A table does not cover the same number of images as ``groups``.
    """
    for name, table in tables.items():
        if len(table.gt_counts) != len(groups):
            raise ValueError(f"{name} 的影像數 {len(table.gt_counts)} 和 groups 的 {len(groups)} 不同")
    weights = block_weights(groups, draws, seed)
    if workers <= 1:
        return _score_draws(tables, weights)
    from concurrent.futures import ProcessPoolExecutor

    chunks = [chunk for chunk in np.array_split(weights, workers) if len(chunk)]
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        parts = list(pool.map(_score_draws, [tables] * len(chunks), chunks))
    return {name: np.concatenate([part[name] for part in parts]) for name in tables}


def rates_at_confidence(
    grid: np.ndarray,
    precision: np.ndarray,
    recall: np.ndarray,
    confidence: float,
) -> dict[str, Any]:
    """Precision, recall, and F1 at one fixed confidence, from per-class curves.

    Each curve gives, for every confidence on ``grid``, the precision or recall of
    the detections at or above that confidence (at one IoU threshold). Values
    between grid points are interpolated linearly.

    Args:
        grid: Increasing confidences, shape ``(K,)``.
        precision: Precision per class, shape ``(C, K)``.
        recall: Recall per class, shape ``(C, K)``.
        confidence: Confidence to read, within ``grid``.

    Returns:
        rates: ``precision`` and ``recall`` (class means), ``f1`` (harmonic mean of
        those two means), and ``per_class``: one ``(precision, recall, f1)`` per class.

    Raises:
        ValueError: The curves do not match ``grid`` or ``confidence`` is outside it.
    """
    grid = np.asarray(grid, dtype=np.float64)
    precision = np.atleast_2d(np.asarray(precision, dtype=np.float64))
    recall = np.atleast_2d(np.asarray(recall, dtype=np.float64))
    if precision.shape != recall.shape or precision.shape[1] != grid.shape[0]:
        raise ValueError(f"曲線形狀 {precision.shape}、{recall.shape} 和信心格點 {grid.shape} 不一致")
    if not grid[0] <= confidence <= grid[-1]:
        raise ValueError(f"信心 {confidence} 不在格點範圍 [{grid[0]}, {grid[-1]}] 內")

    def f1_of(p: float, r: float) -> float:
        return 2.0 * p * r / (p + r) if p + r > 0.0 else 0.0

    per_class = []
    for class_precision, class_recall in zip(precision, recall):
        p = float(np.interp(confidence, grid, class_precision))
        r = float(np.interp(confidence, grid, class_recall))
        per_class.append((p, r, f1_of(p, r)))
    mean_precision = float(np.mean([p for p, _r, _f in per_class])) if per_class else 0.0
    mean_recall = float(np.mean([r for _p, r, _f in per_class])) if per_class else 0.0
    return {"precision": mean_precision, "recall": mean_recall, "f1": f1_of(mean_precision, mean_recall),
            "per_class": per_class}
