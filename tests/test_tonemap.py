"""Tone mapping must stay equal to OpenCV's operators (CPU tensors are fine)."""

import cv2
import numpy as np
import pytest
import torch

from rmvaes.tonemap import linear_tm_gpu, reinhard_tm_gpu


@pytest.fixture
def hdr_rgb() -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.random((48, 64, 3)) ** 3).astype(np.float32) + 1e-3


def _chw(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.transpose(2, 0, 1).copy())


@pytest.mark.parametrize("gamma", [1.0, 2.2])
def test_linear_matches_opencv_tonemap(hdr_rgb, gamma):
    expected = cv2.createTonemap(gamma=gamma).process(hdr_rgb.copy())
    actual = linear_tm_gpu(_chw(hdr_rgb), gamma).numpy().transpose(1, 2, 0)
    # The darkest pixel maps to exactly 0 here; OpenCV leaves ~1e-9 there, which gamma lifts to ~3e-5.
    np.testing.assert_allclose(actual, expected, atol=1e-4)


@pytest.mark.parametrize("gamma", [1.0, 2.2])
def test_reinhard_matches_opencv_on_rgb_order(hdr_rgb, gamma):
    # OpenCV applies RGB2GRAY to whatever order it receives; feeding RGB makes
    # its luminance weights line up with ours.
    expected = cv2.createTonemapReinhard(gamma=gamma, intensity=0, light_adapt=1, color_adapt=0).process(
        hdr_rgb.copy()
    )
    actual = reinhard_tm_gpu(_chw(hdr_rgb), gamma).numpy().transpose(1, 2, 0)
    assert np.isfinite(actual).all()
    # On Linux, OpenCV's final min-max can leave the darkest pixel slightly below 0;
    # pow(x, 1/gamma) then gives NaN there. We clamp to 0 first, so only accept
    # OpenCV NaNs where our output is ~0 and compare everything else.
    opencv_nan = np.isnan(expected)
    assert np.all(actual[opencv_nan] < 1e-3)
    np.testing.assert_allclose(actual[~opencv_nan], expected[~opencv_nan], atol=1e-4)


def test_linear_keeps_constant_image_and_batch_shape():
    constant = torch.full((2, 3, 8, 8), 0.4)
    assert torch.equal(linear_tm_gpu(constant), constant)
    assert linear_tm_gpu(torch.rand(3, 8, 8)).shape == (3, 8, 8)


def test_reinhard_is_finite_on_black_image():
    out = reinhard_tm_gpu(torch.zeros(1, 3, 8, 8))
    assert torch.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1


def test_rejects_wrong_rank():
    with pytest.raises(ValueError):
        linear_tm_gpu(torch.rand(8, 8))
