"""Vectorized scorer: ignore regions, agreement with score_detector and pycocotools, bootstrap."""

import numpy as np
import pytest

from rmvaes.eval.metrics import (
    FALSE_POSITIVE,
    IGNORED,
    IOU_THRESHOLDS,
    MASK_COVERAGE,
    TRUE_POSITIVE,
    bootstrap_map,
    build_match_table,
    coverage_matrix,
    mask_coverage,
    match_image,
    score_detector,
    score_table,
    summed_area,
)

CLASSES = ("car", "person", "truck")


def _boxes(rows):
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def test_ignore_region_removes_only_unmatched_predictions():
    gt = _boxes([[0, 0, 10, 10]])
    ignore = _boxes([[50, 50, 70, 90]])
    preds = _boxes([[0, 0, 10, 10], [52, 52, 68, 88], [60, 60, 80, 100], [200, 200, 210, 210]])
    outcome = match_image(gt, np.array([0]), ignore, preds, np.zeros(4, int), np.array([0.9, 0.8, 0.7, 0.6]))
    assert list(outcome[:, 0]) == [TRUE_POSITIVE, IGNORED, FALSE_POSITIVE, FALSE_POSITIVE]
    # A box lying exactly 50% inside the region is ignored at IoU 0.5 only.
    edge = match_image(
        _boxes([]), np.array([], int), ignore, _boxes([[60, 50, 80, 90]]), np.array([0]), np.array([0.5])
    )
    assert edge[0, 0] == IGNORED and set(edge[0, 1:]) == {FALSE_POSITIVE}


def test_mask_coverage_equals_box_coverage_for_integer_boxes():
    rng = np.random.default_rng(3)
    mask = np.zeros((120, 160), dtype=bool)
    mask[30:90, 40:100] = True
    region = _boxes([[40, 30, 100, 90]])
    corners = rng.integers(0, 150, (200, 2))
    sizes = rng.integers(0, 60, (200, 2))
    boxes = np.concatenate([corners, corners + sizes], axis=1).astype(np.float64)
    expected = coverage_matrix(boxes, region)[:, 0]
    np.testing.assert_allclose(mask_coverage(boxes, summed_area(mask)), expected)
    # Boxes reaching outside the image count their outside part as uncovered.
    assert mask_coverage(_boxes([[130, 100, 190, 140]]), summed_area(np.ones((120, 160), bool)))[0] == pytest.approx(
        30 * 20 / (60 * 40)
    )


def test_mask_region_ignores_mostly_covered_predictions_at_every_threshold():
    mask = np.zeros((100, 100), dtype=bool)
    mask[:, 60:] = True  # ego body on the right
    gt = _boxes([[60, 0, 100, 40]])  # a real object in front of the body still counts
    preds = _boxes([[60, 0, 100, 40], [50, 50, 100, 100], [20, 50, 80, 100], [0, 0, 20, 20]])
    outcome = match_image(
        gt, np.array([0]), _boxes([]), preds, np.zeros(4, int), np.array([0.9, 0.8, 0.7, 0.6]),
        ignore_area=summed_area(mask),
    )
    assert set(outcome[0]) == {TRUE_POSITIVE}
    assert set(outcome[1]) == {IGNORED}  # 80% on the body: ignored even at IoU 0.95
    assert set(outcome[2]) == {FALSE_POSITIVE}  # one third on the body
    assert set(outcome[3]) == {FALSE_POSITIVE}
    assert MASK_COVERAGE == 0.5


def test_mask_region_with_box_regions_keeps_the_crowd_rule_for_boxes():
    mask = np.zeros((100, 100), dtype=bool)
    box_region = _boxes([[0, 0, 40, 40]])
    pred = _boxes([[0, 0, 40, 60]])  # 2/3 inside the box region, off the mask
    outcome = match_image(
        _boxes([]), np.array([], int), box_region, pred, np.array([0]), np.array([0.5]), ignore_area=summed_area(mask)
    )
    expected = np.where(IOU_THRESHOLDS <= 2 / 3, IGNORED, FALSE_POSITIVE)
    np.testing.assert_array_equal(outcome[0], expected)


def test_matching_takes_highest_score_first_and_each_box_once():
    gt = _boxes([[0, 0, 10, 10]])
    preds = _boxes([[0, 0, 10, 9], [0, 0, 10, 10]])
    outcome = match_image(gt, np.array([0]), _boxes([]), preds, np.array([0, 0]), np.array([0.6, 0.9]))
    assert list(outcome[:, 0]) == [FALSE_POSITIVE, TRUE_POSITIVE]
    other_class = match_image(gt, np.array([0]), _boxes([]), _boxes([[0, 0, 10, 10]]), np.array([1]), np.array([0.9]))
    assert other_class[0, 0] == FALSE_POSITIVE


def _random_box(rng, low=8, high=120):
    x, y = rng.uniform(0, 400, 2)
    w, h = rng.uniform(low, high, 2)
    return [x, y, x + w, y + h], w, h


def _random_images(seed, count=40, ignore=True):
    rng = np.random.default_rng(seed)
    images = []
    for _ in range(count):
        gt, preds, regions = [], [], []
        for _ in range(rng.integers(0, 6)):
            box, w, h = _random_box(rng)
            name = CLASSES[rng.integers(0, len(CLASSES))]
            gt.append((name, box))
            if rng.random() < 0.8:
                jitter = rng.normal(0, 0.08, 4) * [w, h, w, h]
                label = name if rng.random() < 0.85 else CLASSES[rng.integers(0, len(CLASSES))]
                preds.append((label, float(rng.uniform(0.2, 1.0)), list(np.add(box, jitter))))
        for _ in range(rng.integers(0, 3) if ignore else 0):
            region, w, h = _random_box(rng, 20, 120)
            regions.append(region)
            if rng.random() < 0.7:
                x, y = region[:2]
                inside = [x + 2, y + 2, x + w * 0.8, y + h * 0.9]
                preds.append((CLASSES[rng.integers(0, len(CLASSES))], float(rng.uniform(0.0, 1.0)), inside))
        for _ in range(rng.integers(0, 5)):
            box, _, _ = _random_box(rng)
            preds.append((CLASSES[rng.integers(0, len(CLASSES))], float(rng.uniform(0.0, 0.9)), box))
        images.append({"gt": gt, "ignore": regions, "pred": preds})
    return images


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_original_scorer_without_ignore_regions(seed):
    images = _random_images(seed, ignore=False)
    records = [
        {
            "id": i,
            "size": (1000, 1000),
            "gt": [{"cls": name, "xyxy": [v / 1000 for v in box]} for name, box in item["gt"]],
            "pred": [{"cls": name, "conf": score, "xyxy": box} for name, score, box in item["pred"]],
        }
        for i, item in enumerate(images)
    ]
    old = score_detector(records, "pred", "size")
    new = score_table(build_match_table(images, CLASSES))["overall"]
    assert new["map50"] == pytest.approx(old["map50"], abs=1e-4)
    assert new["f1"] == pytest.approx(old["f1"], abs=1e-4)
    # The old scorer uses exact thresholds (0.6, recall 0.07); pycocotools' linspace gives
    # 0.6000000000000001 and 0.07000000000000001. With the old floats the two agree to 1e-4.
    assert new["map50_95"] == pytest.approx(old["map50_95"], abs=1e-3)


def _coco_ap(images):
    """Per-class AP at every IoU threshold from pycocotools, with ignore regions as crowd boxes."""
    coco_module = pytest.importorskip("pycocotools.coco")
    cocoeval_module = pytest.importorskip("pycocotools.cocoeval")

    def xywh(box):
        x1, y1, x2, y2 = box
        return [x1, y1, x2 - x1, y2 - y1]

    gts, dts = [], []
    for image_id, item in enumerate(images):
        for name, box in item["gt"]:
            bbox = xywh(box)
            gts.append({"image_id": image_id, "category_id": CLASSES.index(name) + 1, "bbox": bbox,
                        "area": bbox[2] * bbox[3], "iscrowd": 0})
        for region in item["ignore"]:
            bbox = xywh(region)
            for category in range(len(CLASSES)):  # ignore regions apply to every class
                gts.append({"image_id": image_id, "category_id": category + 1, "bbox": bbox,
                            "area": bbox[2] * bbox[3], "iscrowd": 1})
        for name, score, box in item["pred"]:
            dts.append({"image_id": image_id, "category_id": CLASSES.index(name) + 1, "bbox": xywh(box),
                        "score": score})
    for number, annotation in enumerate(gts, start=1):
        annotation["id"] = number
    ground = coco_module.COCO()
    ground.dataset = {
        "images": [{"id": i} for i in range(len(images))],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)],
        "annotations": gts,
    }
    ground.createIndex()
    evaluator = cocoeval_module.COCOeval(ground, ground.loadRes(dts), "bbox")
    evaluator.params.areaRng = [[0, 1e12]]
    evaluator.params.areaRngLbl = ["all"]
    evaluator.params.maxDets = [100000]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, 0]  # (thresholds, recall levels, classes)
    return {
        name: precision[:, :, k].mean(axis=1) for k, name in enumerate(CLASSES) if (precision[:, :, k] > -1).all()
    }


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matches_pycocotools_with_ignore_regions(seed, capsys):
    images = _random_images(seed)
    table = build_match_table(images, CLASSES)
    expected = _coco_ap(images)
    capsys.readouterr()
    scores = score_table(table)["per_class"]
    assert set(expected) == set(scores)
    for name, ap in expected.items():
        assert scores[name]["ap50"] == pytest.approx(ap[0], abs=1e-9)
        assert scores[name]["ap50_95"] == pytest.approx(ap.mean(), abs=1e-9)
    assert (table.outcome == IGNORED).any()


def test_unscored_ground_truth_class_is_an_error():
    with pytest.raises(ValueError):
        build_match_table([{"gt": [("bus", [0, 0, 1, 1])], "ignore": [], "pred": []}], CLASSES)


def test_no_ground_truth_gives_none_and_empty_set_is_safe():
    table = build_match_table([{"gt": [], "ignore": [], "pred": [("car", 0.9, [0, 0, 5, 5])]}], CLASSES)
    assert score_table(table)["overall"]["map50"] is None
    assert score_table(build_match_table([], CLASSES))["overall"]["map50"] is None


def test_weights_equal_duplicated_images():
    images = _random_images(5, count=12)
    weights = np.array([2, 0, 1, 3, 1, 1, 0, 2, 1, 1, 1, 1])
    duplicated = [item for item, w in zip(images, weights) for _ in range(w)]
    weighted = score_table(build_match_table(images, CLASSES), weights)["overall"]
    copied = score_table(build_match_table(duplicated, CLASSES))["overall"]
    for key in ("map50", "map50_95", "f1"):
        assert weighted[key] == pytest.approx(copied[key], abs=1e-9)


def test_bootstrap_is_paired_reproducible_and_checks_sizes():
    images = _random_images(7, count=30)
    table = build_match_table(images, CLASSES)
    groups = [i // 3 for i in range(len(images))]
    first = bootstrap_map({"a": table, "b": table}, groups, draws=50, seed=1)
    again = bootstrap_map({"a": table, "b": table}, groups, draws=50, seed=1)
    np.testing.assert_array_equal(first["a"], again["a"])
    np.testing.assert_array_equal(first["a"], first["b"])  # every method gets the same weights
    assert first["a"].shape == (50, 2) and np.nanstd(first["a"][:, 0]) > 0
    with pytest.raises(ValueError):
        bootstrap_map({"a": table}, groups[:-1], draws=1)


def test_bootstrap_skips_only_rows_that_cannot_change_ap():
    images = _random_images(9, count=30)
    table = build_match_table(images, CLASSES)
    assert sum(table.ap_length) < sum(len(rows) for rows in table.order)  # something is skipped
    rng = np.random.default_rng(0)
    for _ in range(5):
        weights = rng.integers(0, 3, len(images)).astype(float)
        fast = score_table(table, weights, with_f1=False)["overall"]
        full = score_table(table, weights, with_f1=True)["overall"]
        assert fast["map50"] == pytest.approx(full["map50"], abs=1e-12)
        assert fast["map50_95"] == pytest.approx(full["map50_95"], abs=1e-12)


def test_bootstrap_workers_do_not_change_the_result():
    images = _random_images(11, count=20)
    table = build_match_table(images, CLASSES)
    groups = [i // 2 for i in range(len(images))]
    single = bootstrap_map({"a": table}, groups, draws=12, seed=3)
    spread = bootstrap_map({"a": table}, groups, draws=12, seed=3, workers=3)
    np.testing.assert_array_equal(single["a"], spread["a"])


def test_thresholds_match_pycocotools():
    assert len(IOU_THRESHOLDS) == 10 and IOU_THRESHOLDS[0] == 0.5 and IOU_THRESHOLDS[-1] == 0.95
