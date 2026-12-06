"""The torch noise estimator against the numpy reference (runs on CPU)."""

import cv2
import numpy as np
import pytest
import torch

from rmvaes import noise_gpu
from rmvaes.noise import box_residual, estimate_image_noise
from rmvaes.noise_gpu import (
    _key_values,
    _masked_median,
    _mirror_pad,
    _segment_keys,
    box_residual_batch,
    estimate_noise_batch,
    estimate_noise_fast,
)


def test_mirror_pad_matches_opencv_reflect():
    x = np.arange(5 * 7, dtype=np.float32).reshape(5, 7)
    expected = cv2.copyMakeBorder(x, 3, 3, 3, 3, cv2.BORDER_REFLECT)
    assert np.array_equal(_mirror_pad(torch.from_numpy(x)[None, None], 3)[0, 0].numpy(), expected)


@pytest.mark.parametrize("seed", range(3))
def test_masked_median_matches_numpy(seed):
    rng = np.random.default_rng(seed)
    values = torch.from_numpy(rng.normal(size=(40, 51)))
    keep = torch.from_numpy(rng.random((40, 51)) < rng.uniform(0.05, 1.0, (40, 1)))
    keep[:, 0] = True  # every row keeps at least one value
    median = _masked_median(values, keep)[:, 0].numpy()
    expected = [np.median(row[mask]) for row, mask in zip(values.numpy(), keep.numpy())]
    assert np.array_equal(median, expected)


def test_box_residual_batch_matches_numpy():
    rng = np.random.default_rng(5)
    image = rng.random((60, 80))
    image[10:14, 20:24] = 1.0
    mean, residual, usable = box_residual_batch(torch.from_numpy(image)[None, None], window=9)
    ref_mean, ref_residual = box_residual(image, window=9)
    saturated = cv2.blur((image >= 1).astype(np.float64), (9, 9), borderType=cv2.BORDER_REFLECT)
    assert np.abs(mean[0, 0].numpy() - ref_mean).max() < 1e-6
    assert np.abs(residual[0, 0].numpy() - ref_residual).max() < 1e-6
    assert np.array_equal(usable[0, 0].numpy(), saturated == 0)


@pytest.mark.parametrize("stride", [2, 3])
def test_box_residual_batch_with_stride_samples_the_full_result(stride):
    image = torch.from_numpy(np.random.default_rng(5).random((1, 2, 61, 80)))
    image[..., 10:14, 20:24] = 1.0
    full = box_residual_batch(image, window=9)
    sampled = box_residual_batch(image, window=9, stride=stride)
    for whole, part in zip(full, sampled):
        assert part.shape[-2:] == (-(-61 // stride), -(-80 // stride))
        assert torch.allclose(whole[..., ::stride, ::stride].float(), part.float(), atol=1e-6)
    with pytest.raises(ValueError):
        box_residual_batch(image, stride=0)


def test_segment_keys_sort_by_segment_then_value_and_round_trip():
    rng = np.random.default_rng(8)
    values = torch.from_numpy(rng.normal(size=(2, 500)).astype(np.float32))
    values[0, :3] = torch.tensor([0.0, -0.0, float(np.finfo(np.float32).tiny)])
    segment = torch.from_numpy(rng.integers(0, 5, size=(2, 500)))
    keys = _segment_keys(segment, values)
    assert torch.equal(_key_values(keys), values.double())
    ordered, index = keys.sort(dim=1)
    for row in range(2):
        seg, val = segment[row, index[row]].numpy(), values[row, index[row]].numpy()
        expected = np.lexsort((val, seg))
        assert np.array_equal(seg, seg[expected]) and np.array_equal(val, val[expected])


def _noisy_scene(rng, gains):
    yy, xx = np.mgrid[:300, :450] / 450
    clean = 0.03 + 0.4 * (0.5 + 0.5 * np.sin(4 * xx) * np.cos(3 * yy))
    image = np.stack([clean + rng.normal(size=clean.shape) * np.sqrt(g * clean + 1e-4) for g in gains], axis=-1)
    image[-30:, -30:] = 1.0
    return np.clip(image, 0, 1)


def test_estimate_noise_batch_matches_numpy_estimator():
    rng = np.random.default_rng(6)
    images = [_noisy_scene(rng, (0.02, 0.01, 0.015)), _noisy_scene(rng, (0.005, 0.004, 0.006))]
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    fits = estimate_noise_batch(batch, min_count=500)
    for image, image_fits in zip(images, fits):
        reference = estimate_image_noise(image, min_count=500)
        for fit, ref in zip(image_fits, reference):
            # The float32 box mean can move a pixel at a bin edge into the next bin.
            assert np.abs(fit.counts - ref.counts).max() <= 2
            assert np.array_equal(fit.kept, ref.kept)
            assert fit.a == pytest.approx(ref.a, rel=1e-4)
            assert fit.b == pytest.approx(ref.b, rel=1e-3, abs=1e-8)


def test_estimate_noise_batch_marks_unusable_images():
    saturated = torch.ones(1, 3, 64, 64)
    good = torch.from_numpy(_noisy_scene(np.random.default_rng(7), (0.02,) * 3)).permute(2, 0, 1)[None, :, :64, :64]
    fits = estimate_noise_batch(torch.cat([saturated, good.float()]), min_count=50)
    assert fits[0] is None and fits[1] is not None
    with pytest.raises(ValueError):
        estimate_noise_batch(torch.zeros(3, 8, 8))


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_estimate_noise_fast_matches_numpy_mad_estimator(stride, monkeypatch):
    # Small chunks: the two images are handled in separate passes.
    monkeypatch.setattr(noise_gpu, "_CHUNK_ELEMENTS", 3 * 300 * 450)
    rng = np.random.default_rng(6)
    images = [_noisy_scene(rng, (0.02, 0.01, 0.015)), _noisy_scene(rng, (0.005, 0.004, 0.006))]
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    fits = estimate_noise_fast(batch, min_count=500, stride=stride)
    for image, image_fits in zip(images, fits):
        reference = estimate_image_noise(image, min_count=500, statistic="mad", stride=stride)
        for fit, ref in zip(image_fits, reference):
            # The float32 box mean can move a pixel at a bin edge into the next bin.
            assert np.abs(fit.counts - ref.counts).max() <= 2
            assert np.array_equal(fit.kept, ref.kept)
            # Such a move shifts a bin's median by one residual; b is near 0, so compare it on the variances' scale.
            assert fit.a == pytest.approx(ref.a, rel=1e-3)
            assert fit.b == pytest.approx(ref.b, abs=1e-6)


def test_estimate_noise_fast_marks_unusable_images():
    saturated = torch.ones(1, 3, 64, 64)
    good = torch.from_numpy(_noisy_scene(np.random.default_rng(7), (0.02,) * 3)).permute(2, 0, 1)[None, :, :64, :64]
    fits = estimate_noise_fast(torch.cat([saturated, good.float(), saturated]), min_count=200, stride=2)
    assert fits[0] is None and fits[1] is not None and fits[2] is None
    with pytest.raises(ValueError):
        estimate_noise_fast(torch.zeros(3, 8, 8))
