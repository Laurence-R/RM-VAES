"""Pixel operators of the enhancement branch: CLAHE, mask blur, and fusion."""

from __future__ import annotations

import kornia as K
import torch

from rmvaes.config import CLAHE_CLIP_LIMIT, CLAHE_GRID_SIZE, MASK_BLUR_SIGMA


def apply_clahe_gpu(
    hdr: torch.Tensor,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    grid_size: tuple[int, int] = CLAHE_GRID_SIZE,
) -> torch.Tensor:
    """Apply CLAHE on the Y channel of an HDR batch, staying on GPU.

    Args:
        hdr: HDR RGB tensor of shape (N, 3, H, W), float32 in [0, 1].
        clip_limit: CLAHE contrast clip limit. Default 2.0.
        grid_size: Tile grid ``(GH, GW)``. Default (16, 16).

    Returns:
        enhanced: CLAHE-enhanced HDR RGB tensor of the same shape, still on GPU.
    """
    hdr = hdr.clamp(0.0, 1.0)
    ycbcr = K.color.rgb_to_ycbcr(hdr)
    y_channel = ycbcr[:, :1]
    cbcr_channels = ycbcr[:, 1:]
    y_enhanced = K.enhance.equalize_clahe(
        y_channel,
        clip_limit=float(clip_limit),
        grid_size=grid_size,
    )
    enhanced = K.color.ycbcr_to_rgb(torch.cat([y_enhanced, cbcr_channels], dim=1))
    return enhanced.clamp(0.0, 1.0)


def gaussian_kernel_size(sigma: float) -> int:
    """Choose an odd kernel size matching OpenCV ``ksize=(0, 0)`` for 32-bit images.

    Args:
        sigma: Gaussian standard deviation.

    Returns:
        kernel_size: Positive odd integer.
    """
    k = int(round(sigma * 8.0 + 1.0))
    if k % 2 == 0:
        k += 1
    return max(k, 3)


def blur_dark_mask_gpu(dark_mask: torch.Tensor, sigma: float = MASK_BLUR_SIGMA) -> torch.Tensor:
    """Smooth a low-light mask with Kornia's separable 2D Gaussian blur.

    Args:
        dark_mask: Binary or soft mask of shape (N, 1, H, W) on GPU.
        sigma: Gaussian standard deviation. Default 7.0.

    Returns:
        weight_map: Blurred fusion weights of the same shape, values in [0, 1].
    """
    ksize = gaussian_kernel_size(sigma)
    weight_map = K.filters.gaussian_blur2d(
        dark_mask,
        kernel_size=(ksize, ksize),
        sigma=(sigma, sigma),
        border_type="reflect",
        separable=True,
    )
    return weight_map.clamp(0.0, 1.0)


def fuse_hdr_gpu(
    clahe_hdr: torch.Tensor,
    original_hdr: torch.Tensor,
    weight_map: torch.Tensor,
) -> torch.Tensor:
    """Blend CLAHE HDR and original HDR with a low-light weight map (GASGB-Fusion).

    Dark regions (weight near 1) take the CLAHE image; bright regions keep the
    original. Both inputs remain HDR; the result is still HDR.

    Args:
        clahe_hdr: CLAHE-enhanced HDR, shape (N, 3, H, W).
        original_hdr: Original HDR, shape (N, 3, H, W).
        weight_map: Blurred dark mask, shape (N, 1, H, W).

    Returns:
        fused_hdr: Fused HDR tensor of shape (N, 3, H, W) on GPU.
    """
    return clahe_hdr * weight_map + original_hdr * (1.0 - weight_map)
