"""Simplified software ISP: the Baseline for ROD, whose release has no SDR images.

Following Xu et al., "Toward RAW Object Detection" (CVPR 2023), Table 3: only
demosaic, gray-world white balance, and a gamma curve. Their result for this
reduced ISP on 24-bit day frames (AP 52.1) equals the hardware ISP's SDR
images. Steps 1 to 4 (read, white point, demosaic, white balance) live in
:func:`rmvaes.datasets.rod.linear_rgb`; this module adds step 5, the gamma
curve, and the 8-bit rounding. No denoising and no JPEG compression.

Choices of this project, not of the paper: OpenCV bilinear demosaic, gamma 2.2,
and a per-frame percentile white point.
"""

from __future__ import annotations

import numpy as np

GAMMA = 2.2


def simple_isp(linear: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Apply the gamma curve and round to 8 bits.

    Args:
        linear: White-balanced linear RGB in ``[0, 1]``, shape ``(H, W, 3)``.
        gamma: Display gamma; the curve is ``x ** (1 / gamma)``.

    Returns:
        rgb: uint8 array of shape ``(H, W, 3)``, RGB order.
    """
    curved = np.clip(linear, 0.0, 1.0) ** (1.0 / gamma)
    return np.rint(curved * 255.0).astype(np.uint8)
