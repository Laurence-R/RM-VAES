"""LOD annotation reader, COCO-to-LOD class map, and the shared HDR-to-LDR methods."""

from pathlib import Path

import numpy as np
import pytest
import torch
import ultralytics
import yaml

from rmvaes.datasets.lod import read_voc_boxes
from rmvaes.eval.detection import COCO_FOR_LOD, LOD_CLASSES
from rmvaes.methods import HDR_METHODS, render, to_uint8


def test_read_voc_boxes(tmp_path):
    xml = (
        "<annotation><object><name>car</name><difficult>0</difficult>"
        "<bndbox><xmin>14</xmin><ymin>231</ymin><xmax>222</xmax><ymax>322</ymax></bndbox></object></annotation>"
    )
    (tmp_path / "1.xml").write_text(xml, encoding="utf-8")
    assert read_voc_boxes(tmp_path / "1.xml") == [("car", [14.0, 231.0, 222.0, 322.0])]


def test_class_map_uses_real_coco_names_and_covers_every_lod_class():
    coco_yaml = Path(ultralytics.__file__).parent / "cfg" / "datasets" / "coco.yaml"
    coco = set(yaml.safe_load(coco_yaml.read_text(encoding="utf-8"))["names"].values())
    assert set(COCO_FOR_LOD) <= coco
    assert sorted(COCO_FOR_LOD.values()) == sorted(LOD_CLASSES)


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
