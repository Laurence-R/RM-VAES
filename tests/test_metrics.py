"""Detection metrics in rmvaes.eval."""

import numpy as np
import pytest

from rmvaes.eval.metrics import (
    average_precision,
    box_iou,
    count_matches,
    percentile,
    rates_at_confidence,
    score_detector,
)


def test_count_matches_needs_same_class_and_iou():
    gt = [{"cls": "car", "xyxy": [0, 0, 10, 10]}, {"cls": "bus", "xyxy": [20, 20, 40, 40]}]
    preds = [
        {"cls": "car", "conf": 0.9, "xyxy": [0, 0, 10, 10]},
        {"cls": "car", "conf": 0.8, "xyxy": [0, 0, 10, 10]},  # duplicate of a found box
        {"cls": "car", "conf": 0.7, "xyxy": [20, 20, 40, 40]},  # wrong class
    ]
    assert count_matches(gt, preds) == 1
    assert count_matches(gt, []) == 0


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)


def test_average_precision():
    assert average_precision([1.0, 1.0], 2) == pytest.approx(1.0)
    assert average_precision([], 3) == 0.0
    assert average_precision([0.0, 0.0], 0) == 0.0


def _record(image_id, gt_norm, preds, size=(100, 100)):
    return {"id": image_id, "gt": [{"cls": c, "xyxy": b} for c, b in gt_norm], "pred": preds, "size": size}


def test_perfect_detector_scores_one():
    records = [
        _record("a", [("car", [0.1, 0.1, 0.5, 0.5])], [{"cls": "car", "conf": 0.9, "xyxy": [10, 10, 50, 50]}]),
        _record("b", [("bus", [0.2, 0.2, 0.8, 0.8])], [{"cls": "bus", "conf": 0.8, "xyxy": [20, 20, 80, 80]}]),
    ]
    scores = score_detector(records, "pred", "size")
    assert scores == {"map50": 1.0, "map50_95": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_missed_and_false_positive_lower_scores():
    records = [
        _record(
            "a",
            [("car", [0.1, 0.1, 0.5, 0.5]), ("car", [0.6, 0.6, 0.9, 0.9])],
            [{"cls": "car", "conf": 0.9, "xyxy": [10, 10, 50, 50]}, {"cls": "car", "conf": 0.95, "xyxy": [0, 0, 5, 5]}],
        )
    ]
    scores = score_detector(records, "pred", "size")
    assert 0 < scores["map50"] < 1
    assert scores["recall"] == pytest.approx(0.5)


def test_no_ground_truth_gives_none():
    scores = score_detector([_record("a", [], [])], "pred", "size")
    assert set(scores.values()) == {None}


def test_percentile_interpolates():
    assert percentile([], 0.5) == 0.0
    assert percentile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert percentile([5.0], 0.99) == 5.0


def test_rates_at_confidence_reads_and_interpolates_curves():
    grid = np.array([0.0, 0.5, 1.0])
    precision = np.array([[0.2, 0.6, 1.0], [0.4, 0.8, 1.0]])
    recall = np.array([[1.0, 0.6, 0.0], [0.8, 0.4, 0.0]])

    on_grid = rates_at_confidence(grid, precision, recall, 0.5)
    assert on_grid["precision"] == pytest.approx(0.7)
    assert on_grid["recall"] == pytest.approx(0.5)
    assert on_grid["f1"] == pytest.approx(2 * 0.7 * 0.5 / 1.2)
    assert on_grid["per_class"][0] == pytest.approx((0.6, 0.6, 0.6))

    between = rates_at_confidence(grid, precision, recall, 0.25)
    assert between["per_class"][0][:2] == pytest.approx((0.4, 0.8))
    assert between["per_class"][1][:2] == pytest.approx((0.6, 0.6))


def test_rates_at_confidence_handles_empty_classes_and_rejects_bad_input():
    grid = np.array([0.0, 1.0])
    zero = rates_at_confidence(grid, np.zeros((1, 2)), np.zeros((1, 2)), 0.25)
    assert zero["f1"] == 0.0 and zero["per_class"] == [(0.0, 0.0, 0.0)]
    with pytest.raises(ValueError):
        rates_at_confidence(grid, np.zeros((1, 3)), np.zeros((1, 3)), 0.25)
    with pytest.raises(ValueError):
        rates_at_confidence(grid, np.zeros((1, 2)), np.zeros((1, 2)), 1.5)
