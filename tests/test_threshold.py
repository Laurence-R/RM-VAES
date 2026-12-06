"""Otsu dark weight (#58): the threshold against OpenCV, and the weight's shape and edges."""

import cv2
import numpy as np
import pytest
import torch

from rmvaes.encoding import decode_tensor
from rmvaes.pipeline import process_batch
from rmvaes.threshold import otsu_bins, otsu_weights


@pytest.mark.parametrize("seed", range(5))
def test_threshold_matches_opencv_on_8_bit_values(seed):
    rng = np.random.default_rng(seed)
    dark = rng.normal(40 + 10 * seed, 12, 3000)
    bright = rng.normal(170, 25, 2000)
    values = np.clip(np.concatenate([dark, bright]), 0, 255).astype(np.uint8)
    expected, _ = cv2.threshold(values.reshape(50, 100), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rows = torch.from_numpy((values.astype(np.float64) + 0.5) / 256).reshape(1, -1)
    assert int(otsu_bins(rows, bins=256)[0]) == int(expected)


def test_each_row_gets_its_own_threshold_and_a_flat_row_gets_bin_zero():
    rows = torch.tensor([[0.1] * 50 + [0.9] * 50, [0.3] * 50 + [0.5] * 50, [0.7] * 100])
    last = otsu_bins(rows, bins=10).tolist()
    assert 1 <= last[0] < 9 and 3 <= last[1] < 5 and last[2] == 0


def _half_dark(height=800, width=1200, cut=500):
    encoded = torch.full((1, 3, height, width), 0.6)
    encoded[..., :cut] = 0.1
    return decode_tensor(encoded)


def test_weight_is_one_on_the_dark_side_with_a_soft_edge_a_few_pixels_wide():
    weight = otsu_weights(_half_dark())
    assert weight.shape == (1, 1, 800, 1200)
    assert weight[..., :495].min() == 1 and weight[..., 505:].max() == 0
    edge = weight[0, 0, 400, 490:510]
    assert bool((edge[1:] <= edge[:-1]).all()) and 0 < float(edge.sum()) < 20


def test_weights_of_a_batch_equal_the_weights_of_each_frame():
    frames = torch.cat([_half_dark(cut=300), _half_dark(cut=900).flip(-1)])
    batch = otsu_weights(frames)
    assert torch.equal(batch[0:1], otsu_weights(frames[0:1]))
    assert torch.equal(batch[1:2], otsu_weights(frames[1:2]))


def test_the_pipeline_needs_no_segmenter_for_otsu_and_rejects_unknown_sources():
    hdr = torch.full((1, 3, 64, 96), 0.6)
    hdr[..., :40] = 0.05
    result = process_batch(hdr, None, previews=True, denoise=False, weight_source="otsu")
    assert torch.equal(result.mask, otsu_weights(decode_tensor(hdr)))
    with pytest.raises(ValueError):
        process_batch(hdr, None, denoise=False, weight_source="threshold")
    with pytest.raises(ValueError):
        process_batch(hdr, None, denoise=False)
