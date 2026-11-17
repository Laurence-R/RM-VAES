"""CLAHE, mask blur, and GASGB fusion on small CPU tensors."""

import torch

from rmvaes.enhance import apply_clahe_gpu, blur_dark_mask_gpu, fuse_hdr_gpu, gaussian_kernel_size


def test_kernel_size_matches_opencv_rule():
    assert gaussian_kernel_size(7.0) == 57
    assert gaussian_kernel_size(0.1) == 3
    assert all(gaussian_kernel_size(s) % 2 == 1 for s in (0.5, 1.0, 2.5, 7.0))


def test_fusion_endpoints():
    clahe = torch.rand(1, 3, 8, 8)
    original = torch.rand(1, 3, 8, 8)
    assert torch.equal(fuse_hdr_gpu(clahe, original, torch.zeros(1, 1, 8, 8)), original)
    assert torch.equal(fuse_hdr_gpu(clahe, original, torch.ones(1, 1, 8, 8)), clahe)


def test_blur_softens_mask_edge_and_stays_in_range():
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., :, 32:] = 1.0
    weight = blur_dark_mask_gpu(mask, sigma=3.0)
    assert weight.min() >= 0 and weight.max() <= 1
    edge = weight[0, 0, 32, 30:34]
    assert ((edge > 0) & (edge < 1)).all()


def test_clahe_keeps_shape_and_range():
    hdr = torch.rand(2, 3, 64, 64) * 0.2
    out = apply_clahe_gpu(hdr, grid_size=(4, 4))
    assert out.shape == hdr.shape
    assert out.min() >= 0 and out.max() <= 1
    assert out.mean() > hdr.mean()
