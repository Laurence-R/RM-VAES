"""Inputs of experiment A: ROD white point and simplified ISP, annotation readers, class maps, methods."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import ultralytics
import yaml

from rmvaes.baselines.isp import simple_isp
from rmvaes.datasets import rod
from rmvaes.datasets.lod import read_voc_boxes
from rmvaes.eval.detection import COCO_FOR_LOD, COCO_FOR_ROD, LOD_CLASSES, ROD_CLASSES, ROD_IGNORED
from rmvaes.methods import HDR_METHODS, render, to_uint8


def test_decode_mosaic_matches_file_reader(tmp_path):
    raw = np.random.default_rng(0).integers(0, 256, rod.RAW_BYTES, dtype=np.uint8)
    path = tmp_path / "f.raw"
    path.write_bytes(raw.tobytes())
    np.testing.assert_array_equal(rod.decode_mosaic(raw.tobytes()), rod.read_mosaic(path))
    with pytest.raises(ValueError):
        rod.decode_mosaic(b"123")


def test_white_levels_are_percentiles_and_never_below_one():
    mosaic = np.arange(1, 1001, dtype=np.uint32)
    assert rod.white_levels(mosaic, [100]) == [1000.0]
    assert rod.white_levels(mosaic, [99, 50])[0] == pytest.approx(np.percentile(mosaic, 99))
    assert rod.white_levels(np.zeros(10, dtype=np.uint32), [99.5]) == [1.0]


def test_linear_rgb_clips_at_white_and_balances_gray_world():
    rng = np.random.default_rng(1)
    mosaic = rng.integers(0, 4000, (64, 96)).astype(np.uint32)
    mosaic[0::2, 0::2] //= 4  # weak red sites on the RGGB grid
    mosaic[5, 5] = 10**7  # one saturated light
    rgb = rod.linear_rgb(mosaic, 4000.0)
    assert rgb.shape == (64, 96, 3) and rgb.dtype == np.float32
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0
    means = rgb.mean(axis=(0, 1))
    assert means[0] == pytest.approx(means[1], rel=0.02)  # red gained up to green
    darker = rod.linear_rgb(mosaic, 8000.0)
    assert darker.mean() == pytest.approx(rgb.mean() / 2, rel=0.05)  # a higher white point darkens


def test_simple_isp_applies_gamma_and_rounds():
    linear = np.array([[[0.0, 0.25, 1.0], [0.5, 2.0, -1.0]]], dtype=np.float32)
    out = simple_isp(linear)
    assert out.dtype == np.uint8
    expected = np.rint(np.clip(linear, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    np.testing.assert_array_equal(out, expected)
    assert out[0, 0, 1] == 136  # 0.25 ** (1 / 2.2) * 255 = 136.2


def test_read_rod_boxes_from_json_and_txt(tmp_path):
    shapes = [
        {"label": "Car", "points": [[30, 40], [10, 20]], "shape_type": "rectangle"},
        {"label": "Tram", "points": [[1, 2], [3, 4]], "shape_type": "rectangle"},
    ]
    (tmp_path / "a.json").write_text(json.dumps({"shapes": shapes}), encoding="utf-8")
    assert rod.read_boxes(tmp_path / "a.json") == [("Car", [10, 20, 30, 40]), ("Tram", [1, 2, 3, 4])]
    (tmp_path / "b.txt").write_text("Cyclist 5 6 7 8\n\nCar 9 10 11 12\n", encoding="utf-8")
    assert rod.read_boxes(tmp_path / "b.txt") == [("Cyclist", [5, 6, 7, 8]), ("Car", [9, 10, 11, 12])]
    (tmp_path / "c.txt").write_text("Car 1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        rod.read_boxes(tmp_path / "c.txt")
    polygon = [{"label": "Car", "points": [[0, 0], [1, 1], [2, 0]], "shape_type": "polygon"}]
    (tmp_path / "d.json").write_text(json.dumps({"shapes": polygon}), encoding="utf-8")
    with pytest.raises(ValueError):
        rod.read_boxes(tmp_path / "d.json")


def test_read_voc_boxes(tmp_path):
    xml = (
        "<annotation><object><name>car</name><difficult>0</difficult>"
        "<bndbox><xmin>14</xmin><ymin>231</ymin><xmax>222</xmax><ymax>322</ymax></bndbox></object></annotation>"
    )
    (tmp_path / "1.xml").write_text(xml, encoding="utf-8")
    assert read_voc_boxes(tmp_path / "1.xml") == [("car", [14.0, 231.0, 222.0, 322.0])]


def test_class_maps_use_real_coco_names_and_cover_every_scored_class():
    coco_yaml = Path(ultralytics.__file__).parent / "cfg" / "datasets" / "coco.yaml"
    coco = set(yaml.safe_load(coco_yaml.read_text(encoding="utf-8"))["names"].values())
    assert set(COCO_FOR_ROD) <= coco and set(COCO_FOR_LOD) <= coco
    assert sorted(COCO_FOR_ROD.values()) == sorted(ROD_CLASSES)
    assert sorted(COCO_FOR_LOD.values()) == sorted(LOD_CLASSES)
    assert not set(ROD_IGNORED) & set(ROD_CLASSES)


@pytest.mark.parametrize("method", [m for m in HDR_METHODS if m != "l-r"])
def test_methods_keep_shape_and_range(method):
    hdr = torch.rand(2, 3, 64, 96) * 0.3
    ldr = render(method, hdr)
    assert ldr.shape == hdr.shape and float(ldr.min()) >= 0 and float(ldr.max()) <= 1
    images = to_uint8(ldr)
    assert images.shape == (2, 64, 96, 3) and images.dtype == np.uint8


def test_unknown_method_and_missing_segmenter_are_errors():
    with pytest.raises(ValueError):
        render("gamma", torch.rand(1, 3, 8, 8))
    with pytest.raises(ValueError):
        render("l-r", torch.rand(1, 3, 8, 8))
