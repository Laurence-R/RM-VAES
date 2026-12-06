"""Dark-region weight from an Otsu threshold on luminance, the segmenter's ablation (#58).

The threshold is chosen per image on the BT.709-encoded luminance of the
denoised frame, the axis the HBD CLAHE equalizes. To differ from the segmenter
only in the decision rule, the frame is thresholded at the size the segmenter
sees (the letterbox content, long side :data:`rmvaes.config.SEGMENTER_IMGSZ`)
and the binary map is resized back bilinearly, which gives the same few pixels
of soft edge the segmenter's interpolated probabilities have. Everything stays
on the caller's CUDA stream; nothing is copied to the host.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rmvaes.clahe import luminance
from rmvaes.config import OTSU_BINS, SEGMENTER_IMGSZ
from rmvaes.encoding import encode_tensor
from rmvaes.segmenter import letterbox_geometry


def otsu_bins(values: torch.Tensor, bins: int = OTSU_BINS) -> torch.Tensor:
    """Otsu's threshold of every row, as the last bin of the dark class.

    Args:
        values: Shape ``(N, P)``, values in ``[0, 1]``; one image per row.
        bins: Histogram bins spread evenly over ``[0, 1]``.

    Returns:
        last_dark: Shape ``(N,)``, int64 in ``[0, bins − 1]``; bins up to and
        including it form the dark class, as OpenCV's ``THRESH_OTSU`` returns it
        for 256 bins. A row with a single occupied bin has no split and gets bin 0.
    """
    index = (values.clamp(0, 1) * bins).long().clamp_max(bins - 1)
    hist = torch.zeros(values.shape[0], bins, dtype=torch.float64, device=values.device)
    hist.scatter_add_(1, index, torch.ones_like(index, dtype=torch.float64))
    prob = hist / hist.sum(dim=1, keepdim=True)
    omega = prob.cumsum(dim=1)
    mu = (prob * torch.arange(bins, dtype=torch.float64, device=values.device)).cumsum(dim=1)
    mu_total = mu[:, -1:]
    between = (mu_total * omega - mu) ** 2 / (omega * (1 - omega))
    between = torch.where((omega > 0) & (omega < 1), between, -1.0)
    return between.argmax(dim=1)


def otsu_weights(linear: torch.Tensor, imgsz: int = SEGMENTER_IMGSZ, bins: int = OTSU_BINS) -> torch.Tensor:
    """Dark-region weight from Otsu's threshold, shaped like :func:`rmvaes.segmenter.extract_dark_weights`.

    Args:
        linear: Denoised linear RGB, shape ``(N, 3, H, W)``.
        imgsz: Long side of the size the threshold is applied at.
        bins: Histogram bins of the encoded luminance.

    Returns:
        weights: Shape ``(N, 1, H, W)``, float32 in ``[0, 1]``, 1 = dark.
    """
    height, width = int(linear.shape[-2]), int(linear.shape[-1])
    new_h, new_w, *_pad = letterbox_geometry(height, width, imgsz)
    lum = encode_tensor(luminance(linear.float()).clamp(0, 1))
    small = lum if (new_h, new_w) == (height, width) else F.interpolate(
        lum, size=(new_h, new_w), mode="bilinear", align_corners=False)
    last_dark = otsu_bins(small.flatten(1), bins)
    index = (small.clamp(0, 1) * bins).long().clamp_max(bins - 1)
    dark = (index <= last_dark.view(-1, 1, 1, 1)).float()
    if (new_h, new_w) == (height, width):
        return dark
    return F.interpolate(dark, size=(height, width), mode="bilinear", align_corners=False)
