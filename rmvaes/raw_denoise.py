"""Learnable denoising of linear Bayer planes for the ROD pipeline (#108).

A guided filter (He et al., TPAMI 2013) on the four Bayer planes in linear DN,
guided by their mean, whose regularization grows with brightness:
``eps = lambda * window mean of the guide``. Shot noise has a variance
proportional to the signal, so one ``lambda`` smooths dark and bright windows
in proportion to their noise without the sensor's noise parameters; no
variance-stabilizing transform and no inverse are needed (STATUS decision
2026-12-16). ``lambda`` is learned with the detector's loss: one global value,
optionally modulated by a low-resolution map that the parameter predictor
outputs (#110).

The filter needs FP32: the window variance is ``E[g**2] - E[g]**2`` on values
up to 2**24.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from rmvaes.config import RAW_DENOISE_FLOOR, RAW_DENOISE_LAMBDA, RAW_DENOISE_RADIUS
from rmvaes.upsample import resize_bilinear


def box_mean(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Mean over a ``(2r + 1)``-square window, counting only pixels inside the image.

    Args:
        x: Shape ``(N, C, H, W)``.
        radius: Window radius.

    Returns:
        mean: Same shape.
    """
    return F.avg_pool2d(x, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False)


def relative_guided_filter(
    planes: torch.Tensor,
    lam: torch.Tensor | float,
    radius: int = RAW_DENOISE_RADIUS,
    floor: float = RAW_DENOISE_FLOOR,
) -> torch.Tensor:
    """Guided filter whose ``eps`` is ``lam`` times the guide's window mean.

    Each output channel is a local linear function of the guide (the mean of
    the input channels), fitted to that channel with ridge
    ``eps = lam * max(mean_g, floor)``.

    Args:
        planes: Linear values in DN, shape ``(N, C, H, W)``, float32 or float64.
        lam: Positive, in DN; a number or a tensor broadcastable to
            ``(N, 1, H, W)``, evaluated at each window's centre.
        radius: Window radius.
        floor: Smallest window mean used for ``eps``, in DN.

    Returns:
        filtered: Same shape and dtype as ``planes``.
    """
    guide = planes.mean(dim=1, keepdim=True)
    mean_g = box_mean(guide, radius)
    mean_x = box_mean(planes, radius)
    # Rounding can push a flat window's variance below 0.
    var_g = (box_mean(guide * guide, radius) - mean_g**2).clamp_min(0)
    cov = box_mean(guide * planes, radius) - mean_g * mean_x
    eps = lam * mean_g.clamp_min(floor)
    slope = cov / (var_g + eps)
    offset = mean_x - slope * mean_g
    return box_mean(slope, radius) * guide + box_mean(offset, radius)


class RawDenoiser(nn.Module):
    """:func:`relative_guided_filter` with a learned ``lambda``.

    ``lambda = exp(log_lambda + map)``, where ``log_lambda`` is a learned
    scalar and ``map`` an optional low-resolution log-offset (from the
    parameter predictor, #110) upsampled bilinearly to the planes' size
    (:func:`rmvaes.upsample.resize_bilinear`). A map
    of zeros gives the global filter, so a predictor that starts at 0 starts
    from the learned global value.

    Args:
        radius: Window radius.
        init_lambda: Starting ``lambda``, in DN.
    """

    def __init__(self, radius: int = RAW_DENOISE_RADIUS, init_lambda: float = RAW_DENOISE_LAMBDA) -> None:
        super().__init__()
        if radius < 1 or init_lambda <= 0:
            raise ValueError(f"半徑要 ≥ 1、λ 要 > 0：radius={radius}、init_lambda={init_lambda}")
        self.radius = radius
        self.log_lambda = nn.Parameter(torch.tensor(math.log(init_lambda)))

    @property
    def dtype(self) -> torch.dtype:
        """Compute dtype: the parameter's, at least float32, also in a model converted to FP16."""
        return torch.promote_types(self.log_lambda.dtype, torch.float32)

    def lambda_map(self, size: tuple[int, int], log_map: torch.Tensor | None = None) -> torch.Tensor:
        """``lambda`` at every pixel.

        Args:
            size: ``(H, W)`` of the planes.
            log_map: Optional log-offset, shape ``(N, 1, h, w)``.

        Returns:
            lam: Shape ``(N, 1, H, W)``, or ``(1, 1, 1, 1)`` without ``log_map``.

        Raises:
            ValueError: ``log_map`` is not ``(N, 1, h, w)``.
        """
        log_lambda = self.log_lambda.to(self.dtype)
        if log_map is None:
            return log_lambda.exp().view(1, 1, 1, 1)
        if log_map.dim() != 4 or log_map.shape[1] != 1:
            raise ValueError(f"λ 圖的形狀要是 (N, 1, h, w)，收到 {tuple(log_map.shape)}")
        up = resize_bilinear(log_map.to(self.dtype), size)
        return (log_lambda + up).exp()

    def forward(self, planes: torch.Tensor, log_map: torch.Tensor | None = None) -> torch.Tensor:
        """Denoise.

        Args:
            planes: Bayer planes in linear DN, shape ``(N, 4, H, W)``.
            log_map: Optional log-offset of ``lambda``, shape ``(N, 1, h, w)``.

        Returns:
            denoised: Same shape, in :attr:`dtype`; autocast is off inside.

        Raises:
            ValueError: ``planes`` is not 4-D, or the batch sizes differ.
        """
        if planes.dim() != 4:
            raise ValueError(f"輸入的形狀要是 (N, C, H, W)，收到 {tuple(planes.shape)}")
        if log_map is not None and log_map.shape[0] != planes.shape[0]:
            raise ValueError(f"λ 圖有 {log_map.shape[0]} 張，輸入有 {planes.shape[0]} 張")
        # The window variance needs FP32 even when the detector trains with autocast.
        with torch.autocast(planes.device.type, enabled=False):
            lam = self.lambda_map(tuple(planes.shape[-2:]), log_map)
            return relative_guided_filter(planes.to(self.dtype), lam, self.radius)
