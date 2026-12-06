"""Batched torch port of :func:`rmvaes.noise.estimate_image_noise`, for the live pipeline.

The numpy estimator takes about 630 ms on a 1200×800 frame. Here the per-pixel
work (box mean, residual, saturation test, binning, sigma-clipped variances)
runs as tensor operations on the frame's device; only the 16 bins per channel
go to the CPU, where :func:`rmvaes.noise.fit_line` fits the line as before. The
result follows the numpy estimator step for step:

- The box mean uses the same mirrored border as OpenCV's ``BORDER_REFLECT``.
- Medians and quantiles interpolate linearly, as numpy's do. Medians of the
  clipped sets use ``kthvalue`` (a selection, not a sort).
- The sigma clipping runs a fixed number of passes. Once the kept set stops
  changing it stays fixed, so this equals numpy's early exit.

The box filter runs in float32 and the bin statistics in float64, so fits
agree with the numpy estimator to rounding (relative differences around
``1e-6`` in ``a``), not bit for bit.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from rmvaes.config import NOISE_BINS, NOISE_CLIP_SIGMA, NOISE_MIN_COUNT, NOISE_WINDOW
from rmvaes.noise import _MAD_TO_STD, NoiseFit, fit_line

_CLIP_PASSES = 10
_CHUNK_ELEMENTS = 2**24
"""Most residuals clipped at once; larger batches are split into row chunks to bound memory."""


def _mirror_pad(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Pad the last two dimensions like OpenCV's ``BORDER_REFLECT`` (``fedcba|abcdef``).

    Args:
        x: Shape ``(N, C, H, W)``.
        pad: Pixels added on every side; at most ``min(H, W)``.

    Returns:
        padded: Shape ``(N, C, H + 2 pad, W + 2 pad)``.
    """
    height, width = x.shape[-2:]
    rows = torch.cat(
        [torch.arange(pad - 1, -1, -1), torch.arange(height), torch.arange(height - 1, height - 1 - pad, -1)]
    ).to(x.device)
    cols = torch.cat(
        [torch.arange(pad - 1, -1, -1), torch.arange(width), torch.arange(width - 1, width - 1 - pad, -1)]
    ).to(x.device)
    return x.index_select(-2, rows).index_select(-1, cols)


def box_residual_batch(linear: torch.Tensor, window: int = NOISE_WINDOW) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Box mean, scaled residual and usable-pixel mask of a batch.

    Args:
        linear: Linear images, shape ``(N, C, H, W)``, in ``[0, 1]``.
        window: Odd box size.

    Returns:
        mean: Box mean, same shape, float32.
        residual: ``(x - mean) / sqrt(1 - 1 / window**2)``, same shape.
        usable: Boolean, same shape: the window touches no saturated pixel.

    Raises:
        ValueError: ``window`` is not an odd number above 1.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window 必須是大於 1 的奇數：{window}")
    x = linear.float()
    pad = window // 2
    mean = F.avg_pool2d(_mirror_pad(x, pad), window, stride=1)
    saturated = (x >= 1).float()
    usable = F.max_pool2d(_mirror_pad(saturated, pad), window, stride=1) == 0
    residual = (x - mean) / math.sqrt(1 - 1 / window**2)
    return mean, residual, usable


def _interpolate(sorted_rows: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """Value at a fractional index of each sorted row, interpolated linearly as numpy's quantiles are.

    Args:
        sorted_rows: Shape ``(R, L)``, each row ascending.
        position: Shape ``(R, K)``, fractional indices inside the rows.

    Returns:
        values: Shape ``(R, K)``.
    """
    below = position.floor().long()
    above = position.ceil().long()
    low = sorted_rows.gather(1, below)
    return low + (sorted_rows.gather(1, above) - low) * (position - below)


def _masked_median(values: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Row-wise median of the kept values, interpolated like ``np.median``.

    ``kthvalue`` takes one rank for all rows, so the values left out of each
    row are replaced by ``-inf`` and ``+inf`` in the proportion that moves the
    row's own middle onto the same position.

    Args:
        values: Shape ``(R, L)``.
        keep: Boolean, same shape; at least one value per row.

    Returns:
        median: Shape ``(R, 1)``.
    """
    length = values.shape[1]
    count = keep.sum(dim=1, keepdim=True)
    lower = (count - 1) // 2
    middle = (length - 1) // 2
    dropped = ~keep
    order = dropped.cumsum(dim=1)
    below = dropped & (order <= middle - lower)
    inf = torch.tensor(float("inf"), dtype=values.dtype, device=values.device)
    padded = torch.where(keep, values, torch.where(below, -inf, inf))
    first = padded.kthvalue(middle + 1, dim=1, keepdim=True).values
    second = padded.kthvalue(min(middle + 2, length), dim=1, keepdim=True).values
    return torch.where(count % 2 == 0, (first + second) / 2, first)


def _clipped_variances(values: torch.Tensor, valid: torch.Tensor, sigma: float) -> torch.Tensor:
    """Row-wise :func:`rmvaes.noise.clipped_variance` of a padded matrix.

    Same passes as the numpy version: median and MAD of the kept values, keep
    what lies within ``sigma`` robust standard deviations of the median, stop
    when nothing changes. Medians come from :func:`_masked_median`, so nothing
    is sorted, and a row that has settled leaves the later passes.

    Args:
        values: Shape ``(R, L)``, float64.
        valid: Boolean, same shape; padding is ``False``.
        sigma: Cut in robust standard deviations.

    Returns:
        variances: Shape ``(R,)``.
    """
    keep = valid.clone()
    active = torch.arange(values.shape[0], device=values.device)
    for _ in range(_CLIP_PASSES):
        rows, mask, ok = values[active], keep[active], valid[active]
        center = _masked_median(rows, mask)
        scale = _MAD_TO_STD * _masked_median((rows - center).abs(), mask)
        new = ok & ((rows - center).abs() <= sigma * scale)
        new = torch.where(scale == 0, mask, new)
        changed = (new != mask).any(dim=1)
        keep[active] = new
        active = active[changed]
        if active.numel() == 0:
            break
    zero = torch.zeros((), dtype=values.dtype, device=values.device)
    count = keep.sum(dim=1).clamp_min(1)
    mean = torch.where(keep, values, zero).sum(dim=1) / count
    return torch.where(keep, (values - mean[:, None]) ** 2, zero).sum(dim=1) / count


def _channel_bins(
    mean: torch.Tensor, residual: torch.Tensor, bins: int, min_count: int
) -> tuple[torch.Tensor, list[torch.Tensor], list[int]] | None:
    """Split one channel's usable pixels into equal-count bins of the box mean.

    Pixels between the 1st and 99th percentile of the box mean are cut into
    ``bins`` groups at the quantiles of that range, like the numpy estimator.
    After one sort the groups are slices.

    Args:
        mean: Box means of the usable pixels, 1-D.
        residual: Residuals of the same pixels.
        bins: Number of bins.
        min_count: Smallest bin kept.

    Returns:
        means: Mean of each kept bin, float64.
        residuals: The residuals of each kept bin.
        counts: Size of each kept bin.
        ``None`` when too few pixels or bins are left.
    """
    size = mean.numel()
    if size < 2 * min_count:
        return None
    m, order = mean.double().sort()
    r = residual.double()[order]
    row = m[None, :]
    low, high = _interpolate(row, torch.tensor([[0.01, 0.99]], dtype=m.dtype, device=m.device) * (size - 1))[0]
    first = torch.searchsorted(m, low, right=False)
    inner = torch.searchsorted(m, high, right=True) - first
    steps = torch.linspace(0, 1, bins + 1, dtype=m.dtype, device=m.device)
    edges = _interpolate(row, (first + (inner - 1) * steps)[None, :])[0]
    bounds = torch.stack(
        [torch.searchsorted(m, edges[:-1], right=False), torch.searchsorted(m, edges[1:], right=False)]
    )
    sums = torch.cat([m.new_zeros(1), m.cumsum(0)])
    starts, stops = bounds.tolist()
    keep = [k for k, (start, stop) in enumerate(zip(starts, stops)) if stop - start >= min_count]
    if len(keep) < 2:
        return None
    lo = bounds[0, keep]
    hi = bounds[1, keep]
    means = (sums[hi] - sums[lo]) / (hi - lo)
    residuals = [r[starts[k] : stops[k]] for k in keep]
    return means, residuals, [stops[k] - starts[k] for k in keep]


def estimate_noise_batch(
    linear: torch.Tensor,
    window: int = NOISE_WINDOW,
    bins: int = NOISE_BINS,
    min_count: int = NOISE_MIN_COUNT,
    sigma: float = NOISE_CLIP_SIGMA,
) -> list[list[NoiseFit] | None]:
    """Estimate ``(a, b)`` of every channel of every image in a batch.

    Args:
        linear: Linear images, shape ``(N, C, H, W)``, in ``[0, 1]``, on any device.
        window: Box size of the residual.
        bins: Number of intensity bins.
        min_count: Smallest bin that is kept.
        sigma: Cut of the sigma-clipped variance.

    Returns:
        fits: Per image, one :class:`rmvaes.noise.NoiseFit` per channel, or
            ``None`` for an image where some channel has fewer than two usable
            bins (for example an almost saturated frame).

    Raises:
        ValueError: ``linear`` is not 4-D.
    """
    if linear.ndim != 4:
        raise ValueError(f"需要 (N, C, H, W) 影像，收到形狀 {tuple(linear.shape)}")
    mean, residual, usable = box_residual_batch(linear, window)
    channels: list[tuple[int, int, torch.Tensor, list[torch.Tensor], list[int]]] = []
    failed: set[int] = set()
    for n in range(linear.shape[0]):
        for c in range(linear.shape[1]):
            keep = usable[n, c]
            split = _channel_bins(mean[n, c][keep], residual[n, c][keep], bins, min_count)
            if split is None:
                failed.add(n)
                continue
            channels.append((n, c, *split))

    rows = [r for *_, residuals, _counts in channels for r in residuals]
    if rows:
        values = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        lengths = torch.tensor([r.numel() for r in rows], device=linear.device)
        valid = torch.arange(values.shape[1], device=linear.device)[None, :] < lengths[:, None]
        step = max(1, _CHUNK_ELEMENTS // values.shape[1])
        variances = torch.cat(
            [_clipped_variances(values[i : i + step], valid[i : i + step], sigma) for i in range(0, len(rows), step)]
        ).cpu().numpy()
        bin_means = torch.cat([means for _n, _c, means, _r, _k in channels]).cpu().numpy()
    else:
        variances = bin_means = np.zeros(0)

    fits: list[list[NoiseFit | None]] = [[None] * linear.shape[1] for _ in range(linear.shape[0])]
    offset = 0
    for n, c, _means, _residuals, counts in channels:
        size = len(counts)
        m = bin_means[offset : offset + size]
        v = variances[offset : offset + size]
        k = np.asarray(counts, dtype=np.int64)
        offset += size
        if n in failed:
            continue
        a, b, r2, kept = fit_line(m, v, k)
        predicted = np.maximum(a * m[kept] + b, 1e-30)
        error = float(np.median(np.abs(v[kept] - predicted) / predicted))
        fits[n][c] = NoiseFit(a=a, b=b, r2=r2, error=error, means=m, variances=v, counts=k, kept=kept)
    return [None if n in failed else row for n, row in enumerate(fits)]  # type: ignore[misc]
