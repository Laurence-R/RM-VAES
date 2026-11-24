"""Headerless 24-bit ROD RAW decoding."""

import numpy as np

from rmvaes.datasets.rod import (
    RAW_BYTES,
    RAW_HEIGHT,
    RAW_WIDTH,
    _read_pixels,
    bit_depth_for_scale,
    infer_full_scale,
    list_rod_files,
    load_rod_frame,
)


def test_full_scale_ignores_rare_saturated_codes():
    pixels = np.full(10_000, 200, dtype=np.uint32)
    pixels[:5] = 1_000_000
    assert infer_full_scale(pixels) == 255
    assert infer_full_scale(np.full(100, 40_000, dtype=np.uint32)) == 65535
    assert bit_depth_for_scale(65535) == 16


def test_little_endian_24bit_samples(tmp_path):
    raw = np.zeros(RAW_BYTES, dtype=np.uint8)
    raw[:3] = [0x01, 0x02, 0x03]
    path = tmp_path / "frame.raw"
    path.write_bytes(raw.tobytes())
    pixels = _read_pixels(path)
    assert pixels.shape == (RAW_HEIGHT, RAW_WIDTH)
    assert pixels[0, 0] == 0x030201

    hdr, scale = load_rod_frame(path)
    assert hdr.shape == (3, RAW_HEIGHT, RAW_WIDTH)
    assert float(hdr.min()) >= 0 and float(hdr.max()) <= 1
    assert scale == 255


def test_list_skips_wrong_size(tmp_path):
    (tmp_path / "bad.raw").write_bytes(b"123")
    paths, problems = list_rod_files(tmp_path)
    assert paths == []
    assert "尺寸不符" in problems[0]
    assert list_rod_files(tmp_path / "missing")[1][0].startswith("缺少資料夾")
