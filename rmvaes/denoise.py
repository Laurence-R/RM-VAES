"""Denoising of linear images: GAT, guided filter, exact unbiased inverse GAT.

Noise in a linear LOD image follows ``variance = a * mean + b`` per channel
(:mod:`rmvaes.noise`). The generalized Anscombe transformation (GAT) turns it
into noise of variance about 1 everywhere, a guided filter smooths it there,
and Mäkitalo & Foi's closed-form exact unbiased inverse (IEEE TIP 2013) brings
the result back. All steps are differentiable tensor operations and run on any
device.

Mapping ``(a, b)`` to the GAT's Poisson-Gaussian form ``z = a * P + n`` with
``n ~ N(mu, s**2)``: ``b = s**2 - a * mu``. A negative ``b`` (as on LOD, where
the mean carries a small offset) is ``s = 0`` and ``mu = -b / a``. A channel
with ``a <= 0`` is treated as pure Gaussian noise of variance ``b``; its
transformation is a plain division by ``sqrt(b)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from rmvaes.config import DENOISE_EPS, DENOISE_RADIUS, NOISE_MAX_ERROR
from rmvaes.noise import NoiseFit, estimate_image_noise

_SQRT_3_2 = math.sqrt(1.5)


def _closed_form_floor() -> float:
    """Where the closed-form inverse has its minimum; below it the formula turns back up."""
    low, high = 0.5, 3.0
    for _ in range(60):
        mid = (low + high) / 2
        slope = 0.5 * mid - 0.25 * _SQRT_3_2 / mid**2 + 2.75 / mid**3 - 1.875 * _SQRT_3_2 / mid**4
        low, high = (mid, high) if slope < 0 else (low, mid)
    return (low + high) / 2


D_FLOOR = _closed_form_floor()
"""Smallest GAT value the closed-form inverse is used at (about 0.838); below it the output is 0."""


def reliable(fit: NoiseFit, max_error: float = NOISE_MAX_ERROR) -> bool:
    """Whether a channel fit is good enough to denoise with.

    Args:
        fit: One channel's fit.
        max_error: Largest accepted :attr:`NoiseFit.error`.

    Returns:
        ok: The fit's error is finite and at most ``max_error``.
    """
    return bool(np.isfinite(fit.error) and fit.error <= max_error)


def _channel_params(fit: NoiseFit) -> tuple[float, float]:
    """``(a, b)`` of one fit; ``a <= 0`` becomes Gaussian noise of the median kept variance."""
    if fit.a > 0:
        return fit.a, fit.b
    kept = fit.variances[fit.kept] if fit.kept.any() else fit.variances
    return 0.0, float(np.median(kept)) if kept.size else 0.0


def noise_params(fits: Sequence[Sequence[NoiseFit]], max_error: float = NOISE_MAX_ERROR) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn per-channel noise fits into the ``(a, b)`` that :func:`denoise` takes.

    A fit with ``a <= 0`` has no usable signal-dependent term; it becomes
    Gaussian noise (``a = 0``) whose variance is the median of the bins the
    line was fitted to.

    A fit that is not :func:`reliable` borrows the median ``(a, b)`` of the
    image's reliable channels. LOD's frames are not white-balanced, so the
    channels share the sensor gain and their noise is of the same order (the
    largest over the smallest ``a`` of an image's reliable channels is 1.9 at
    the median on train). A collapsed fit instead reads almost no noise, and
    its transform would scale the channel by thousands. When no channel is
    reliable the fits are used as they are; :func:`rmvaes.pipeline.estimate_noise_params`
    then skips the image.

    Args:
        fits: One list of channel fits per image, as
            :func:`rmvaes.noise.estimate_image_noise` returns.
        max_error: Largest fit error of a reliable channel.

    Returns:
        a: Shape ``(N, C)``, float32.
        b: Shape ``(N, C)``, float32.
    """
    a, b = [], []
    for image in fits:
        params = [_channel_params(fit) for fit in image]
        good = [p for fit, p in zip(image, params) if reliable(fit, max_error)]
        if good and len(good) < len(params):
            fallback = (float(np.median([p[0] for p in good])), float(np.median([p[1] for p in good])))
            params = [p if reliable(fit, max_error) else fallback for fit, p in zip(image, params)]
        a.append([p[0] for p in params])
        b.append([p[1] for p in params])
    return torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)


def _split(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel GAT constants.

    Args:
        a: Shape ``(N, C)``.
        b: Shape ``(N, C)``.

    Returns:
        poisson: Boolean ``(N, C, 1, 1)``, channels with ``a > 0``.
        gain: ``a`` where Poisson, else 1, shape ``(N, C, 1, 1)``.
        sigma2: Normalized Gaussian variance ``s**2 / a**2`` where Poisson, else ``b``.
        mu: Gaussian mean ``mu`` where Poisson, else 0.
    """
    a = a[..., None, None].float()
    b = b[..., None, None].float()
    poisson = a > 0
    gain = torch.where(poisson, a, torch.ones_like(a))
    s2 = b.clamp_min(0)
    sigma2 = torch.where(poisson, s2 / gain**2, b.clamp_min(1e-12))
    mu = torch.where(poisson, (s2 - b) / gain, torch.zeros_like(b))
    return poisson, gain, sigma2, mu


def gat(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Generalized Anscombe transformation, ``(2 / a) * sqrt(a * x + 3/8 * a**2 + b)``.

    Args:
        x: Linear image, shape ``(N, C, H, W)``.
        a: Noise slope per image and channel, shape ``(N, C)``.
        b: Noise intercept, shape ``(N, C)``.

    Returns:
        v: Transformed image whose noise has variance about 1.
    """
    poisson, gain, sigma2, mu = _split(a, b)
    z = (x - mu) / gain
    stabilized = 2 * torch.sqrt((z + 0.375 + sigma2).clamp_min(0))
    return torch.where(poisson, stabilized, x / torch.sqrt(sigma2))


def gat_inverse(v: torch.Tensor, a: torch.Tensor, b: torch.Tensor, unbiased: bool = True) -> torch.Tensor:
    """Invert :func:`gat`.

    The algebraic inverse undoes :func:`gat` exactly but is biased when applied
    to a denoised (averaged) value, because the square root is concave. The
    exact unbiased inverse returns the mean that would produce that expected
    transformed value; Mäkitalo & Foi's closed form is used, held at 0 below
    :data:`D_FLOOR`.

    Args:
        v: Transformed values, shape ``(N, C, H, W)``.
        a: Same as for :func:`gat`.
        b: Same as for :func:`gat`.
        unbiased: Use the exact unbiased inverse (for denoised values) instead
            of the algebraic one.

    Returns:
        x: Linear image.
    """
    poisson, gain, sigma2, mu = _split(a, b)
    if unbiased:
        d = v.clamp_min(D_FLOOR)
        z = (
            0.25 * d**2
            + 0.25 * _SQRT_3_2 / d
            - 1.375 / d**2
            + 0.625 * _SQRT_3_2 / d**3
            - 0.125
            - sigma2
        ).clamp_min(0)
    else:
        z = (v / 2) ** 2 - 0.375 - sigma2
    return torch.where(poisson, gain * z + mu, v * torch.sqrt(sigma2))


def box_mean(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Mean over a ``(2r + 1)``-square window, counting only pixels inside the image.

    Args:
        x: Shape ``(N, C, H, W)``.
        radius: Window radius.

    Returns:
        mean: Same shape.
    """
    return F.avg_pool2d(x, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False)


def guided_filter(guide: torch.Tensor, x: torch.Tensor, radius: int, eps: float) -> torch.Tensor:
    """He et al.'s guided filter with a one-channel guide.

    Each output channel is a local linear function of the guide, fitted to
    ``x`` with ridge ``eps``.

    Args:
        guide: Shape ``(N, 1, H, W)``.
        x: Shape ``(N, C, H, W)``.
        radius: Window radius.
        eps: Regularization, in the units of ``guide`` squared.

    Returns:
        filtered: Same shape as ``x``.
    """
    mean_g = box_mean(guide, radius)
    mean_x = box_mean(x, radius)
    # Rounding can push the variance of a flat window below 0; with ``eps`` that
    # would divide by zero or flip the slope's sign.
    var_g = (box_mean(guide * guide, radius) - mean_g**2).clamp_min(0)
    cov = box_mean(guide * x, radius) - mean_g * mean_x
    slope = cov / (var_g + eps)
    offset = mean_x - slope * mean_g
    return box_mean(slope, radius) * guide + box_mean(offset, radius)


def denoise(
    linear: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    radius: int = DENOISE_RADIUS,
    eps: float = DENOISE_EPS,
) -> torch.Tensor:
    """Denoise a linear RGB batch: GAT, guided filter, exact unbiased inverse.

    The guide is the mean of the three transformed channels, whose noise
    variance is about a third of one channel's. ``eps`` is in units of the
    stabilized noise variance (1): a window whose guide varies less than that
    is flattened, one that varies much more keeps its edges.

    Args:
        linear: Linear RGB, shape ``(N, 3, H, W)``.
        a: Noise slope per image and channel, shape ``(N, 3)``; ``<= 0`` means
            Gaussian noise of variance ``b``.
        b: Noise intercept, shape ``(N, 3)``.
        radius: Guided-filter window radius.
        eps: Guided-filter regularization.

    Returns:
        denoised: Linear RGB of the same shape, in ``[0, 1]``.

    Raises:
        ValueError: Shapes do not match.
    """
    if linear.dim() != 4 or a.shape != linear.shape[:2] or b.shape != linear.shape[:2]:
        raise ValueError(f"形狀不符：影像 {tuple(linear.shape)}、a {tuple(a.shape)}、b {tuple(b.shape)}")
    x = linear.float()
    a, b = a.to(x.device), b.to(x.device)
    v = gat(x, a, b)
    smooth = guided_filter(v.mean(dim=1, keepdim=True), v, radius, eps)
    return gat_inverse(smooth, a, b).clamp(0.0, 1.0)


def denoise_image(linear: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """Estimate one frame's noise and denoise it, the way the new pipeline does.

    Args:
        linear: Decoded linear frame, ``(H, W, 3)`` RGB.
        device: Where to denoise.

    Returns:
        denoised: Shape ``(1, 3, H, W)``, float32, in ``[0, 1]``.

    Raises:
        ValueError: The noise cannot be estimated (too few usable pixels).
    """
    a, b = noise_params([estimate_image_noise(np.asarray(linear, dtype=np.float32))])
    x = torch.from_numpy(np.ascontiguousarray(linear, dtype=np.float32)).permute(2, 0, 1)[None].to(device)
    return denoise(x, a.to(device), b.to(device))
