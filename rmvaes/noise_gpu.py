"""Batched torch ports of :func:`rmvaes.noise.estimate_image_noise`.

:func:`estimate_noise_fast` is what the live pipeline runs (#59): every second
residual in each direction and the median absolute deviation of each bin, the
numpy estimator with ``statistic="mad", stride=NOISE_STRIDE``. All channels of
the batch are handled at once by a few sorts, and the bins reach the host in
one copy, where :func:`rmvaes.noise.fit_line` fits the lines.

:func:`estimate_noise_batch` is the full estimate (every residual, iterated
sigma clipping), about 40 ms a frame. The numpy estimator takes about 630 ms
on a 1200×800 frame. Here the per-pixel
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

from rmvaes.config import NOISE_BINS, NOISE_CLIP_SIGMA, NOISE_MIN_COUNT, NOISE_STRIDE, NOISE_WINDOW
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

    def indices(size: int) -> torch.Tensor:
        # Built on the device: a host tensor copied over would make the host wait.
        index = torch.arange(-pad, size + pad, device=x.device)
        return torch.where(index < 0, -1 - index, torch.where(index >= size, 2 * size - 1 - index, index))

    return x.index_select(-2, indices(height)).index_select(-1, indices(width))


def box_residual_batch(
    linear: torch.Tensor, window: int = NOISE_WINDOW, stride: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Box mean, scaled residual and usable-pixel mask of a batch.

    Args:
        linear: Linear images, shape ``(N, C, H, W)``, in ``[0, 1]``.
        window: Odd box size.
        stride: Only at every ``stride``-th pixel in each direction, from the
            top-left one; the box still averages every pixel.

    Returns:
        mean: Box mean, shape ``(N, C, ceil(H / stride), ceil(W / stride))``, float32.
        residual: ``(x - mean) / sqrt(1 - 1 / window**2)``, same shape.
        usable: Boolean, same shape: the window touches no saturated pixel.

    Raises:
        ValueError: ``window`` is not an odd number above 1, or ``stride`` is below 1.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window 必須是大於 1 的奇數：{window}")
    if stride < 1:
        raise ValueError(f"stride 至少是 1：{stride}")
    x = linear.float()
    pad = window // 2
    mean = F.avg_pool2d(_mirror_pad(x, pad), window, stride=stride)
    saturated = (x >= 1).float()
    usable = F.max_pool2d(_mirror_pad(saturated, pad), window, stride=stride) == 0
    residual = (x[..., ::stride, ::stride] - mean) / math.sqrt(1 - 1 / window**2)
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
        fits[n][c] = _fit(m, v, k)
    return [None if n in failed else row for n, row in enumerate(fits)]  # type: ignore[misc]


def _fit(means: np.ndarray, variances: np.ndarray, counts: np.ndarray) -> NoiseFit:
    """Fit the line through one channel's bins, as :func:`rmvaes.noise.estimate_noise` does.

    Args:
        means: Bin means.
        variances: Bin variances.
        counts: Bin sizes, int64.

    Returns:
        fit: The channel's noise model.
    """
    a, b, r2, kept = fit_line(means, variances, counts)
    predicted = np.maximum(a * means[kept] + b, 1e-30)
    error = float(np.median(np.abs(variances[kept] - predicted) / predicted))
    return NoiseFit(a=a, b=b, r2=r2, error=error, means=means, variances=variances, counts=counts, kept=kept)


_SIGN = 1 << 31
_LOW = (1 << 32) - 1


def _segment_keys(segment: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Pack a segment id and a float32 value into an int64 that sorts by segment, then value.

    The value's bits are mapped to an unsigned integer of the same order (set
    the sign bit of non-negative floats, flip every bit of negative ones).

    Args:
        segment: Non-negative integer ids.
        values: Same shape, any float dtype; rounded to float32.

    Returns:
        keys: Same shape, int64.
    """
    bits = values.float().view(torch.int32).long() & _LOW
    ordered = torch.where(bits >= _SIGN, bits ^ _LOW, bits | _SIGN)
    return (segment.long() << 32) | ordered


def _key_values(keys: torch.Tensor) -> torch.Tensor:
    """The float32 values packed by :func:`_segment_keys`, as float64."""
    ordered = keys & _LOW
    bits = torch.where(ordered >= _SIGN, ordered ^ _SIGN, ordered ^ _LOW)
    bits = torch.where(bits >= _SIGN, bits - (1 << 32), bits)
    return bits.int().view(torch.float32).double()


def _segment_medians(keys: torch.Tensor, offsets: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Median of each segment of sorted keys, interpolated like ``np.median``.

    Args:
        keys: Shape ``(R, L)``, sorted along rows; segment ``k`` of row ``r``
            fills ``offsets[r, k]`` up to ``offsets[r, k] + sizes[r, k]``.
        offsets: Shape ``(R, K)``.
        sizes: Shape ``(R, K)``. An empty segment gets a meaningless value.

    Returns:
        medians: Shape ``(R, K)``, float64.
    """
    position = (offsets + (sizes - 1).clamp_min(0) / 2).clamp(max=keys.shape[1] - 1)
    below = position.floor().long()
    above = position.ceil().long()
    low = _key_values(keys.gather(1, below))
    return low + (_key_values(keys.gather(1, above)) - low) * (position - below)


def _bin_statistics(
    linear: torch.Tensor, window: int, bins: int, stride: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean, MAD variance and size of every bin of every channel, on the device.

    The bins are those of :func:`_channel_bins`, found for all rows at once:
    one sort of the box means, then ``searchsorted`` for the percentiles and
    the edges. Each bin's median and MAD come from sorting ``(bin, value)``
    keys, so the bins of a row lie one after another, each in order.

    Args:
        linear: Shape ``(N, C, H, W)``.
        window: Box size of the residual.
        bins: Number of bins.
        stride: Residual sampling step.

    Returns:
        means: Shape ``(N * C, bins)``, float64.
        variances: Same shape, ``(1.4826 * MAD)**2``.
        sizes: Same shape, int64.
        usable: Shape ``(N * C,)``, usable residuals of each row.
    """
    rows = linear.shape[0] * linear.shape[1]
    mean, residual, usable = box_residual_batch(linear, window, stride)
    usable = usable.reshape(rows, -1)
    length = usable.shape[1]
    sorted_means, order = torch.where(usable, mean.reshape(rows, -1), torch.inf).sort(dim=1)
    m = sorted_means.double()
    count = usable.sum(dim=1)

    last = (count - 1).clamp_min(0)[:, None]
    span = torch.tensor([[0.01, 0.99]], dtype=m.dtype, device=m.device)
    low_high = _interpolate(m, (last * span).clamp(max=length - 1))
    first = torch.searchsorted(m, low_high[:, :1].contiguous(), right=False)
    inner = torch.searchsorted(m, low_high[:, 1:].contiguous(), right=True) - first
    steps = torch.linspace(0, 1, bins + 1, dtype=m.dtype, device=m.device)[None, :]
    edges = _interpolate(m, (first + (inner - 1).clamp_min(0) * steps).clamp(max=length - 1))
    bounds = torch.searchsorted(m, edges.contiguous(), right=False)
    start, stop = bounds[:, :-1], bounds[:, 1:]
    sizes = stop - start

    position = torch.arange(length, device=m.device).expand(rows, length).contiguous()
    segment = torch.searchsorted(start.contiguous(), position, right=True) - 1
    inside = (segment >= 0) & (position < stop[:, -1:])
    segment = torch.where(inside, segment, bins)
    sums = torch.cat([m.new_zeros(rows, 1), torch.where(inside, m, 0).cumsum(dim=1)], dim=1)
    means = (sums.gather(1, stop) - sums.gather(1, start)) / sizes.clamp_min(1)

    # Values outside every bin carry id ``bins`` and sort after the bins.
    offsets = start - start[:, :1]
    keys, _ = _segment_keys(segment, residual.reshape(rows, -1).gather(1, order)).sort(dim=1)
    centers = _segment_medians(keys, offsets, sizes)
    ids = keys >> 32
    padded = torch.cat([centers, centers.new_zeros(rows, 1)], dim=1)
    deviation = (_key_values(keys) - padded.gather(1, ids)).abs()
    keys, _ = _segment_keys(ids, deviation).sort(dim=1)
    variances = (_MAD_TO_STD * _segment_medians(keys, offsets, sizes)) ** 2
    return means, variances, sizes, count


def estimate_noise_fast(
    linear: torch.Tensor,
    window: int = NOISE_WINDOW,
    bins: int = NOISE_BINS,
    min_count: int = NOISE_MIN_COUNT,
    stride: int = NOISE_STRIDE,
) -> list[list[NoiseFit] | None]:
    """The pipeline's noise estimate: MAD of every ``stride``-th residual, all channels at once.

    Equals :func:`rmvaes.noise.estimate_image_noise` with ``statistic="mad"``
    and the same ``stride``, to rounding (residuals are float32 here). The
    host waits once, for the bins.

    Args:
        linear: Linear images, shape ``(N, C, H, W)``, in ``[0, 1]``, on any device.
        window: Box size of the residual.
        bins: Number of intensity bins.
        min_count: Smallest bin that is kept, in full-resolution pixels (a bin
            needs ``min_count // stride**2`` residuals).
        stride: Residual sampling step in each direction.

    Returns:
        fits: As :func:`estimate_noise_batch`.

    Raises:
        ValueError: ``linear`` is not 4-D.
    """
    if linear.ndim != 4:
        raise ValueError(f"需要 (N, C, H, W) 影像，收到形狀 {tuple(linear.shape)}")
    images, channels = linear.shape[:2]
    pixels = math.ceil(linear.shape[2] / stride) * math.ceil(linear.shape[3] / stride) * channels
    step = max(1, _CHUNK_ELEMENTS // pixels)
    parts = [_bin_statistics(linear[i : i + step], window, bins, stride) for i in range(0, images, step)]
    means, variances, sizes, count = (torch.cat(column) for column in zip(*parts))
    host = torch.stack([means, variances, sizes.double(), count.double()[:, None].expand_as(means)]).cpu().numpy()
    least = max(1, min_count // stride**2)

    fits: list[list[NoiseFit] | None] = []
    for n in range(images):
        row: list[NoiseFit] | None = []
        for c in range(channels):
            m, v, k, usable = host[:, n * channels + c]
            k = k.astype(np.int64)
            keep = k >= least
            if usable[0] < 2 * least or keep.sum() < 2:
                row = None
                break
            row.append(_fit(m[keep], v[keep], k[keep]))
        fits.append(row)
    return fits
