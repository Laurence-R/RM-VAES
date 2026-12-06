"""The LibRaw tone curve and the Poisson-Gaussian noise estimator."""

import cv2
import numpy as np
import pytest
import torch

from rmvaes.encoding import decode, decode_tensor, encode, encode_tensor, libraw_curve
from rmvaes.noise import (
    box_residual,
    clipped_variance,
    estimate_image_noise,
    estimate_noise,
    fit_line,
    mad_variance,
)


def test_libraw_curve_matches_bt709_constants():
    curve = libraw_curve()
    # rawpy's default (1/2.222, 4.5) is LibRaw's take on BT.709: toe near 0.018, offset near 0.099.
    assert curve.toe == pytest.approx(0.018, abs=0.001)
    assert curve.offset == pytest.approx(0.099, abs=0.001)
    # The two segments meet with the same value and the same slope.
    power_value = (1 + curve.offset) * curve.toe**curve.power - curve.offset
    power_slope = (1 + curve.offset) * curve.power * curve.toe ** (curve.power - 1)
    assert power_value == pytest.approx(curve.toe_encoded, rel=1e-9)
    assert power_slope == pytest.approx(curve.slope, rel=1e-6)


def test_decode_inverts_encode_and_is_monotonic():
    x = np.linspace(0, 1, 100001)
    y = encode(x)
    assert np.all(np.diff(y) > 0)
    assert y[0] == 0 and y[-1] == pytest.approx(1.0)
    assert np.max(np.abs(decode(y) - x)) < 1e-12
    assert np.all(decode(np.array([-0.1, 1.2])) == np.array([0.0, 1.0]))


def test_tensor_versions_match_numpy():
    x = np.linspace(0, 1, 10001)
    assert np.abs(encode_tensor(torch.from_numpy(x)).numpy() - encode(x)).max() < 1e-12
    assert np.abs(decode_tensor(torch.from_numpy(x)).numpy() - decode(x)).max() < 1e-12


def test_libraw_curve_rejects_curves_without_a_toe():
    with pytest.raises(ValueError):
        libraw_curve(power=2.0, slope=4.5)


def test_clipped_variance_ignores_sparse_outliers():
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.1, 200_000)
    values[:4000] = rng.uniform(1.0, 5.0, 4000)  # 2 % edges
    assert clipped_variance(values) == pytest.approx(0.01, rel=0.02)
    with pytest.raises(ValueError):
        clipped_variance(np.array([]))


def test_mad_variance_is_the_gaussian_variance_and_ignores_sparse_outliers():
    rng = np.random.default_rng(0)
    values = rng.normal(0.3, 0.1, 200_000)
    assert mad_variance(values) == pytest.approx(0.01, rel=0.02)
    values[:4000] = rng.uniform(1.0, 5.0, 4000)  # 2 % edges
    assert mad_variance(values) == pytest.approx(0.01, rel=0.06)
    with pytest.raises(ValueError):
        mad_variance(np.array([]))


def test_box_residual_keeps_white_noise_variance():
    rng = np.random.default_rng(1)
    _, residual = box_residual(rng.normal(0, 0.05, (600, 600)), window=9)
    assert residual.var() == pytest.approx(0.0025, rel=0.02)
    with pytest.raises(ValueError):
        box_residual(np.zeros((10, 10)), window=4)


def test_fit_line_recovers_a_line_including_a_negative_intercept():
    m = np.linspace(0.05, 0.5, 10)
    a, b, r2, kept = fit_line(m, 0.02 * m + 1e-4, np.full(10, 1000))
    assert (a, b, r2) == pytest.approx((0.02, 1e-4, 1.0), rel=1e-6) and kept.all()
    a, b, _, _ = fit_line(m, 0.02 * (m - 0.03), np.full(10, 1000))
    assert (a, -b / a) == pytest.approx((0.02, 0.03), rel=1e-6)
    # A bin that measures no variance and a bin full of texture are dropped.
    v = 0.02 * m + 1e-4
    v[0], v[6] = 1e-12, 3 * v[6]
    a, b, _, kept = fit_line(m, v, np.full(10, 1000))
    assert a == pytest.approx(0.02, rel=1e-6) and list(np.flatnonzero(~kept)) == [0, 6]
    # Up to half the bins may be off the line: the bright end of a night image.
    m = np.linspace(0.02, 0.8, 16)
    v = 0.02 * (m - 0.01) * (1 + 0.02 * np.cos(7 * m))
    v[9:] = [0.03, 0.05, 0.02, 0.001, 0.004, 0.06, 0.002]
    a, b, _, kept = fit_line(m, v, np.full(16, 1000))
    assert (a, -b / a) == pytest.approx((0.02, 0.01), rel=0.05)
    assert kept[:9].all() and not kept[9:].any()
    with pytest.raises(ValueError):
        fit_line(m[:1], m[:1], np.ones(1))


def _scene(height, width, rng):
    """Smooth gradients, a few sharp-edged blocks, and a dark corner clipped to zero."""
    yy, xx = np.mgrid[:height, :width] / max(height, width)
    clean = 0.03 + 0.4 * (0.5 + 0.5 * np.sin(4 * xx) * np.cos(3 * yy))
    blocks = cv2.resize(rng.random((height // 50, width // 50)), (width, height), interpolation=cv2.INTER_NEAREST)
    return clean + 0.1 * (blocks > 0.7)


def test_estimate_noise_recovers_known_parameters():
    rng = np.random.default_rng(2)
    clean = _scene(800, 1200, rng)
    a, b = 0.01, 2e-4
    noisy = clean + rng.normal(size=clean.shape) * np.sqrt(a * clean + b)
    noisy[:100, :100] = 0.0  # a dead corner must not pull the fit
    noisy[-60:, -60:] = 1.0  # nor a saturated one
    fit = estimate_noise(np.clip(noisy, 0, 1))
    assert fit.a == pytest.approx(a, rel=0.08)
    assert fit.b == pytest.approx(b, rel=0.4)
    assert fit.r2 > 0.95
    assert fit.variance(0.2) == pytest.approx(a * 0.2 + b, rel=0.05)


def test_estimate_noise_on_demosaiced_noise_is_close_to_the_true_variance():
    """Bayer noise, bilinear demosaic: the per-pixel variance is the target."""
    rng = np.random.default_rng(3)
    height, width, a, b = 600, 900, 0.02, 2e-4

    def demosaic(level):
        bayer = level + rng.normal(size=level.shape) * np.sqrt(a * level + b)
        raw = np.clip(bayer * 16384 + 8192, 0, 65535).astype(np.uint16)  # offset keeps negative noise
        return (cv2.cvtColor(raw, cv2.COLOR_BayerBG2RGB).astype(np.float64) - 8192) / 16384

    green = demosaic(_scene(height, width, rng))[..., 1]
    fit = estimate_noise(green)
    for level in (0.15, 0.3):
        flat = demosaic(np.full((height, width), level))[..., 1]
        assert fit.variance(flat.mean()) / flat.var() == pytest.approx(1.0, abs=0.15)


def test_estimate_image_noise_fits_each_channel():
    rng = np.random.default_rng(4)
    clean = _scene(400, 600, rng)
    gains = (0.02, 0.01, 0.015)
    image = np.stack([clean + rng.normal(size=clean.shape) * np.sqrt(g * clean) for g in gains], axis=-1)
    fits = estimate_image_noise(np.clip(image, 0, 1), min_count=500)
    # Gains stay well above the texture level; on quieter images texture biases ``a`` upward (see rmvaes.noise).
    assert [f.a for f in fits] == pytest.approx(gains, rel=0.1)
    with pytest.raises(ValueError):
        estimate_image_noise(clean)


def test_estimate_image_noise_with_mad_and_stride_fits_each_channel():
    rng = np.random.default_rng(4)
    clean = _scene(400, 600, rng)
    gains = (0.02, 0.01, 0.015)
    image = np.stack([clean + rng.normal(size=clean.shape) * np.sqrt(g * clean) for g in gains], axis=-1)
    fits = estimate_image_noise(np.clip(image, 0, 1), min_count=500, statistic="mad", stride=2)
    # A quarter of the residuals: the texture bias spreads a little more than with every residual.
    assert [f.a for f in fits] == pytest.approx(gains, rel=0.15)
    # A bin needs min_count // stride**2 residuals.
    assert all(f.counts.sum() <= 200 * 300 for f in fits)


@pytest.mark.parametrize("options", [{"statistic": "mean"}, {"stride": 0}])
def test_estimate_noise_rejects_unknown_options(options):
    with pytest.raises(ValueError):
        estimate_noise(np.full((50, 50), 0.5), **options)
