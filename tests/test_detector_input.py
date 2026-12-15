"""Tests for the ROD detector input: square-root storage and fixed transforms (#103)."""

import math

import numpy as np
import pytest
import torch

from rmvaes.datasets.rod import WHITE_LEVEL
from rmvaes.detector_input import (
    CODE_MAX,
    FULL_SCALE,
    LOG_KNEE,
    decode_sqrt,
    detector_input,
    encode_sqrt,
    half_rgb_dn,
)

WHITE = max(WHITE_LEVEL.values())


def test_half_rgb_dn_takes_red_blue_and_averages_greens():
    mosaic = np.array([[10, 20, 11, 21], [30, 40, 31, 41]], dtype=np.uint32)
    rgb = half_rgb_dn(mosaic)
    assert rgb.shape == (1, 2, 3)
    assert rgb.dtype == np.float32
    np.testing.assert_array_equal(rgb[0, 0], [10, 25, 40])
    np.testing.assert_array_equal(rgb[0, 1], [11, 26, 41])


def test_half_rgb_dn_rejects_odd_sides():
    with pytest.raises(ValueError):
        half_rgb_dn(np.zeros((3, 4), dtype=np.uint32))


def test_white_level_fits_the_sqrt_code():
    codes = encode_sqrt(np.array([0.0, 1.0, WHITE]))
    assert codes.dtype == np.uint16
    assert codes[0] == 0 and codes[1] == 16
    assert codes[-1] <= CODE_MAX


def test_sqrt_round_trip_error_is_far_below_the_noise():
    dn = np.geomspace(1, WHITE, 2000)
    back = decode_sqrt(torch.from_numpy(encode_sqrt(dn).astype(np.float32) / CODE_MAX)).double().numpy()
    noise = np.sqrt(4.9 * dn)  # night noise std (#102)
    assert np.max(np.abs(back - dn) / noise) < 0.06


def test_encode_rejects_negative_and_too_large():
    with pytest.raises(ValueError):
        encode_sqrt(np.array([-1.0]))
    with pytest.raises(ValueError):
        encode_sqrt(np.array([(CODE_MAX / 16 + 1) ** 2]))


@pytest.mark.parametrize("transform", ["linear", "log"])
def test_transforms_are_monotone_in_unit_range_and_keep_dtype(transform):
    dn = np.geomspace(1, WHITE, 500)
    scaled = torch.from_numpy(encode_sqrt(dn).astype(np.float32) / CODE_MAX).reshape(1, 1, 1, -1)
    out = detector_input(scaled, transform)
    assert out.dtype == torch.float32
    values = out.flatten()
    assert values.min() >= 0 and values.max() <= 1
    assert torch.all(values[1:] >= values[:-1])
    assert detector_input(scaled.half(), transform).dtype == torch.float16


def test_linear_and_log_values():
    scaled = torch.tensor([0.0, 1.0]).reshape(1, 1, 1, 2)
    top = (CODE_MAX / 16) ** 2
    linear = detector_input(scaled, "linear").flatten()
    assert linear[0] == 0 and math.isclose(linear[1].item(), min(top / FULL_SCALE, 1.0), rel_tol=1e-6)
    log = detector_input(scaled, "log").flatten()
    expected = math.log1p(top / LOG_KNEE) / math.log1p(FULL_SCALE / LOG_KNEE)
    assert log[0] == 0 and math.isclose(log[1].item(), expected, rel_tol=1e-6)


def test_half_precision_decoding_does_not_overflow():
    scaled = torch.tensor([0.98], dtype=torch.float16).reshape(1, 1, 1, 1)
    assert torch.isfinite(detector_input(scaled, "log")).all()


def test_unknown_transform():
    with pytest.raises(ValueError):
        detector_input(torch.zeros(1, 3, 2, 2), "gamma")
