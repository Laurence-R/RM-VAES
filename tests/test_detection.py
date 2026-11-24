"""YOLO ground-truth reading and class-name mapping in rmvaes.eval.detection."""

import pytest

from rmvaes.eval.detection import load_class_names, map_class_name, read_yolo_gt


def test_map_class_name():
    assert map_class_name("motorcycle") == "motorbike"
    assert map_class_name("car") == "car"


def test_load_class_names_list_and_mapping(tmp_path):
    listed = tmp_path / "list.yaml"
    listed.write_text("names: [car, motorcycle]\n", encoding="utf-8")
    assert load_class_names(listed) == ["car", "motorcycle"]

    mapped = tmp_path / "map.yaml"
    mapped.write_text("names:\n  1: bus\n  0: car\n", encoding="utf-8")
    assert load_class_names(mapped) == ["car", "bus"]


def test_read_yolo_gt(tmp_path):
    label = tmp_path / "1.txt"
    label.write_text("1 0.5 0.5 0.2 0.4\nbad line\n7 0.1 0.1 0.2 0.2\n", encoding="utf-8")
    boxes = read_yolo_gt(label, ["car", "motorcycle"])
    assert [box["cls"] for box in boxes] == ["motorbike", "7"]
    assert boxes[0]["xyxy"] == pytest.approx([0.4, 0.3, 0.6, 0.7])
    assert boxes[0]["normalized"] is True
    assert read_yolo_gt(tmp_path / "missing.txt", ["car"]) == []
