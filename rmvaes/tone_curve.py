"""Learnable tone curve for the ROD pipeline (#109).

Two steps (STATUS decision 2026-12-16):

1. A fixed log, the #103 ``log`` baseline: ``u = log1p(DN / k) / log1p(FULL_SCALE / k)``
   with ``k = LOG_KNEE``, so ``u`` in ``[0, 1]`` gives every segment below the
   same ratio of brightness (about 4.8x for 8 segments).
2. A monotone piecewise-linear curve ``y = f(u)`` of ``K`` equal segments whose
   slopes are ``K * softmax(theta)``. The slopes are positive and average 1, so
   ``f`` rises, ``f(0) = 0`` and ``f(1) = 1`` for any ``theta``; ``theta = 0``
   gives ``f(u) = u``, the baseline.

``theta`` is a learned global vector, optionally offset by a low-resolution map
from the parameter predictor (#110). The map's curves are turned into knots at
its own resolution and the knots are upsampled bilinearly, so each pixel's
curve is a weighted mean of its neighbouring cells' curves and stays monotone
with the same end points. R, G and B share the curve.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from rmvaes.config import TONE_SEGMENTS
from rmvaes.detector_input import FULL_SCALE, LOG_KNEE
from rmvaes.upsample import resize_bilinear


def log_encode(dn: torch.Tensor) -> torch.Tensor:
    """The fixed first step, the #103 ``log`` transform.

    Args:
        dn: Linear values in DN, any shape; negatives count as 0.

    Returns:
        u: Same shape, in ``[0, 1]``.
    """
    return (torch.log1p(dn.clamp_min(0) / LOG_KNEE) / math.log1p(FULL_SCALE / LOG_KNEE)).clamp(0.0, 1.0)


def curve_knots(theta: torch.Tensor) -> torch.Tensor:
    """Knot heights of the curves that ``theta`` describes.

    Args:
        theta: Shape ``(N, K, h, w)``, one curve per cell.

    Returns:
        knots: Shape ``(N, K + 1, h, w)``; ``knots[:, i]`` is ``f(i / K)``, from 0 to 1.
    """
    rise = torch.softmax(theta, dim=1)  # slope / K of each segment
    return torch.cat([torch.zeros_like(rise[:, :1]), rise.cumsum(dim=1)], dim=1)


def apply_curve(u: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Evaluate piecewise-linear curves.

    Args:
        u: Values in ``[0, 1]``, shape ``(N, C, H, W)``.
        knots: Shape ``(N, K + 1, H, W)``, or ``(N or 1, K + 1, 1, 1)`` for one curve per image;
            ``C`` must not exceed ``K + 1``.

    Returns:
        y: Same shape as ``u``.
    """
    segments = knots.shape[1] - 1
    knots = knots.expand(u.shape[0], -1, *u.shape[-2:])
    pos = u * segments
    # NaN (e.g. torch.empty warm-up input) would cast to an out-of-range index; it stays NaN through frac.
    index = torch.nan_to_num(pos.detach(), nan=0.0).floor().clamp(0, segments - 1)
    frac = pos - index
    index = index.long()
    low = torch.gather(knots, 1, index)
    high = torch.gather(knots, 1, index + 1)
    return low + (high - low) * frac


class ToneCurve(nn.Module):
    """Learnable tone curve from linear DN to ``[0, 1]``.

    Args:
        segments: ``K``, the number of equal segments in log-encoded brightness.
    """

    def __init__(self, segments: int = TONE_SEGMENTS) -> None:
        super().__init__()
        if segments < 1:
            raise ValueError(f"段數要 ≥ 1，收到 {segments}")
        self.segments = segments
        self.theta = nn.Parameter(torch.zeros(segments))

    @property
    def dtype(self) -> torch.dtype:
        """Compute dtype: the parameters', at least float32, also in a model converted to FP16."""
        return torch.promote_types(self.theta.dtype, torch.float32)

    def knots(self, size: tuple[int, int], theta_map: torch.Tensor | None = None) -> torch.Tensor:
        """Knots of every pixel's curve.

        Args:
            size: ``(H, W)`` of the image.
            theta_map: Optional offset of ``theta``, shape ``(N, K, h, w)``.

        Returns:
            knots: ``(N, K + 1, H, W)``, or ``(1, K + 1, 1, 1)`` without ``theta_map``.

        Raises:
            ValueError: ``theta_map`` is not ``(N, K, h, w)``.
        """
        theta = self.theta.to(self.dtype).view(1, -1, 1, 1)
        if theta_map is None:
            return curve_knots(theta)
        if theta_map.dim() != 4 or theta_map.shape[1] != self.segments:
            raise ValueError(f"θ 圖的形狀要是 (N, {self.segments}, h, w)，收到 {tuple(theta_map.shape)}")
        knots = curve_knots(theta + theta_map.to(theta.dtype))
        if knots.shape[-2:] == tuple(size):
            return knots
        return resize_bilinear(knots, size)

    def forward(self, dn: torch.Tensor, theta_map: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the curve.

        Args:
            dn: Linear values in DN, shape ``(N, C, H, W)`` with ``C <= K + 1`` (``half_rgb``: 3).
            theta_map: Optional offset of ``theta``, shape ``(N, K, h, w)``.

        Returns:
            y: Same shape, in ``[0, 1]``, in :attr:`dtype`; autocast is off inside.

        Raises:
            ValueError: ``dn`` is not 4-D, has too many channels, or the batch sizes differ.
        """
        if dn.dim() != 4 or dn.shape[1] > self.segments + 1:
            raise ValueError(f"輸入的形狀要是 (N, C, H, W) 且 C ≤ {self.segments + 1}，收到 {tuple(dn.shape)}")
        if theta_map is not None and theta_map.shape[0] != dn.shape[0]:
            raise ValueError(f"θ 圖有 {theta_map.shape[0]} 張，輸入有 {dn.shape[0]} 張")
        # DN up to 2**24 and the knots' upsampling stay in FP32 when the detector trains with autocast.
        with torch.autocast(dn.device.type, enabled=False):
            u = log_encode(dn.to(self.dtype))
            return apply_curve(u, self.knots(tuple(dn.shape[-2:]), theta_map)).clamp(0.0, 1.0)
