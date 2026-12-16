"""Bilinear resizing of parameter maps as matrix products."""

import pytest
import torch
import torch.nn.functional as F

from rmvaes.upsample import bilinear_matrix, resize_bilinear


@pytest.mark.parametrize(("small", "size"), [((1, 1), (5, 7)), ((2, 3), (16, 24)), ((58, 90), (928, 1440)),
                                             ((7, 5), (10, 11)), ((9, 12), (4, 5))])
def test_matches_interpolate(small, size):
    x = torch.randn((2, 3, *small), generator=torch.Generator().manual_seed(0))
    want = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    assert torch.allclose(resize_bilinear(x, size), want, atol=1e-5)


def test_rows_sum_to_one():
    assert torch.allclose(bilinear_matrix(928, 58).sum(dim=1), torch.ones(928, dtype=torch.float32))


def test_gradient_matches_interpolate():
    x = torch.randn((1, 2, 3, 4), dtype=torch.float64, requires_grad=True)
    w = torch.randn((1, 2, 13, 17), dtype=torch.float64)
    (resize_bilinear(x, (13, 17)) * w).sum().backward()
    ours = x.grad.clone()
    x.grad = None
    (F.interpolate(x, size=(13, 17), mode="bilinear", align_corners=False) * w).sum().backward()
    assert torch.allclose(ours, x.grad)


def test_matrix_first_built_in_inference_mode_still_trains():
    # A validation pass under inference_mode may build the cached matrix first.
    with torch.inference_mode():
        resize_bilinear(torch.zeros(1, 1, 3, 5), (31, 37))
    x = torch.randn((1, 1, 3, 5), requires_grad=True)
    resize_bilinear(x, (31, 37)).sum().backward()
    assert x.grad is not None
