"""Tests for the ROD frame and label readers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rmvaes.datasets import rod


def test_decode_mosaic_reads_little_endian_24_bit() -> None:
    values = np.zeros((rod.RAW_HEIGHT, rod.RAW_WIDTH), dtype=np.uint32)
    values[0, :4] = [0, 1, 0x123456, (1 << 24) - 1]
    values[-1, -1] = 0xABCDEF
    data = np.stack([(values >> shift) & 0xFF for shift in (0, 8, 16)], axis=-1).astype(np.uint8).tobytes()

    mosaic = rod.decode_mosaic(data)

    assert mosaic.dtype == np.uint32
    assert mosaic.shape == (rod.RAW_HEIGHT, rod.RAW_WIDTH)
    np.testing.assert_array_equal(mosaic, values)


def test_decode_mosaic_rejects_wrong_size() -> None:
    with pytest.raises(ValueError, match="大小不符"):
        rod.decode_mosaic(b"\x00" * (rod.RAW_BYTES - 3))


def test_read_boxes_json_orders_corners(tmp_path: Path) -> None:
    path = tmp_path / "day-02000.json"
    shapes = [
        {"label": "Car", "points": [[30, 40], [10, 20]], "shape_type": "rectangle"},
        {"label": "Tram", "points": [[1, 2], [3, 4]], "shape_type": "rectangle"},
    ]
    path.write_text(json.dumps({"shapes": shapes}), encoding="utf-8")

    assert rod.read_boxes(path) == [("Car", [10, 20, 30, 40]), ("Tram", [1, 2, 3, 4])]


def test_read_boxes_txt_and_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "night-06010.txt"
    path.write_text("Pedestrian 2101 1131 2113 1179\n\nCyclist 5 9 1 2\n", encoding="utf-8")
    empty = tmp_path / "night-06011.txt"
    empty.write_text("", encoding="utf-8")

    assert rod.read_boxes(path) == [("Pedestrian", [2101, 1131, 2113, 1179]), ("Cyclist", [1, 2, 5, 9])]
    assert rod.read_boxes(empty) == []


@pytest.mark.parametrize(
    ("content", "suffix", "message"),
    [
        ("Car 1 2 3\n", ".txt", "格式不符"),
        ("Bus 1 2 3 4\n", ".txt", "未知的類別"),
        (json.dumps({"shapes": [{"label": "Car", "points": [[0, 0]], "shape_type": "polygon"}]}), ".json", "形狀"),
        ("", ".xml", "格式"),
    ],
)
def test_read_boxes_rejects_bad_labels(tmp_path: Path, content: str, suffix: str, message: str) -> None:
    path = tmp_path / f"day-00000{suffix}"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        rod.read_boxes(path)


def test_stem_round_trip() -> None:
    assert rod.parse_stem("night-06010") == ("night", 6010)
    assert rod.frame_stem("day", 7) == "day-00007"
    with pytest.raises(ValueError):
        rod.parse_stem("dusk-00001")
