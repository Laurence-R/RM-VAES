"""Estimate the Poisson-Gaussian noise model ``variance = a * mean + b`` from one image.

Only works on linear data: decode LOD ``RAW_dark`` with
:func:`rmvaes.encoding.decode` first. Each channel gets its own ``(a, b)``.

Method, after Foi et al. (2008):

1. Subtract a ``window x window`` box mean; the residual holds the noise and a
   little texture. Windows that touch a saturated pixel (1) are skipped,
   because saturation removes the noise.
2. Group pixels by their box mean and take a sigma-clipped variance in each
   group. Clipping drops edges and small highlights. Plain variance is the
   default, not the median absolute deviation: after demosaicing the noise
   variance differs between Bayer sites, and on a simulated mosaic the MAD of
   such a mixture underestimated it by about a quarter. The live pipeline uses
   the MAD anyway (``statistic="mad"``, every second residual): it is one pass
   instead of up to ten, and on LOD's train pairs it denoised better (#59).
3. Fit ``a`` and ``b`` by weighted least squares. ``b`` may be negative.

On LOD the variance is a straight line in the mean, but the line crosses zero
at a small positive mean: ``variance = a * (mean - offset)``. The black level
is clipped at 0 on the Bayer data before the exposure gain and the demosaic,
which lifts the mean of dark pixels. A clipped-Gaussian model fitted worse than
the plain line, so the line is kept and the offset is reported as
``-b / a``. Windows touching a pixel at exactly 0 are not skipped: keeping only
windows that happen to stay above 0 would bias the variance.

Known biases. Demosaicing correlates neighbouring pixels, so some noise power
sits in the box mean itself: on a simulated bilinear demosaic the estimate came
out 5-10 % low with ``window = 9``. Texture does the opposite: on quiet images it
is a larger share of the residual, so ``a`` reads high and ``r2`` drops; treat
fits with a low ``r2`` as unreliable.

All functions are pure: arrays in, numbers out.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rmvaes.config import NOISE_BINS, NOISE_CLIP_SIGMA, NOISE_MIN_COUNT, NOISE_WINDOW

_MAD_TO_STD = 1.4826


@dataclass(frozen=True)
class NoiseFit:
    """Noise model of one channel.

    Attributes:
        a: Signal-dependent (shot) term.
        b: Intercept. Negative on LOD, where the mean carries a small offset.
        r2: Coefficient of determination of the line over the kept bins. Low for
            a nearly flat line even when it fits well; prefer ``error``.
        error: Median ``|measured - predicted| / predicted`` over the kept bins.
        means: Mean intensity of each bin.
        variances: Sigma-clipped residual variance of each bin.
        counts: Pixels in each bin.
        kept: Bins the line was fitted to; the rest were outliers.
    """

    a: float
    b: float
    r2: float
    error: float
    means: np.ndarray
    variances: np.ndarray
    counts: np.ndarray
    kept: np.ndarray

    def variance(self, mean: np.ndarray | float) -> np.ndarray | float:
        """Predicted noise variance at a linear intensity.

        Args:
            mean: Linear intensity.

        Returns:
            variance: ``a * mean + b``.
        """
        return self.a * mean + self.b

    @property
    def offset(self) -> float:
        """Mean at which the predicted variance reaches zero, ``-b / a``."""
        return -self.b / self.a if self.a else float("nan")


def box_residual(channel: np.ndarray, window: int = NOISE_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Split a channel into its box mean and a residual scaled to the noise level.

    The residual is divided by ``sqrt(1 - 1 / window**2)`` so that white noise of
    variance ``s`` leaves a residual of variance ``s``.

    Args:
        channel: 2-D linear image.
        window: Odd box size.

    Returns:
        mean: Box mean, same shape.
        residual: Scaled ``channel - mean``.

    Raises:
        ValueError: ``window`` is not an odd number above 1.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window 必須是大於 1 的奇數：{window}")
    x = np.asarray(channel, dtype=np.float64)
    mean = cv2.blur(x, (window, window), borderType=cv2.BORDER_REFLECT)
    return mean, (x - mean) / np.sqrt(1 - 1 / window**2)


def clipped_variance(values: np.ndarray, sigma: float = NOISE_CLIP_SIGMA, iterations: int = 10) -> float:
    """Variance after repeatedly dropping values far from the median.

    The cut is ``sigma`` robust standard deviations (MAD-based). For Gaussian data
    with ``sigma = 4`` it removes less than 0.01 % of the points, so no
    correction is applied.

    Args:
        values: 1-D sample.
        sigma: Cut in robust standard deviations.
        iterations: Most passes; stops early when the kept set no longer changes.

    Returns:
        variance: Variance of the kept values.

    Raises:
        ValueError: ``values`` is empty.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        raise ValueError("沒有資料可算變異數")
    keep = np.ones(v.size, dtype=bool)
    for _ in range(iterations):
        kept = v[keep]
        center = np.median(kept)
        scale = _MAD_TO_STD * np.median(np.abs(kept - center))
        if scale == 0:
            break
        new = np.abs(v - center) <= sigma * scale
        if np.array_equal(new, keep):
            break
        keep = new
    return float(v[keep].var())


def mad_variance(values: np.ndarray) -> float:
    """Variance from the median absolute deviation, ``(1.4826 * MAD)**2``.

    Consistent for Gaussian data. The residuals of a bin are skewed (their
    median sits about 0.3 standard deviations below 0 on LOD), so the deviation
    is taken from the median, not from 0.

    Args:
        values: 1-D sample.

    Returns:
        variance: Robust variance estimate.

    Raises:
        ValueError: ``values`` is empty.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        raise ValueError("沒有資料可算變異數")
    return float((_MAD_TO_STD * np.median(np.abs(v - np.median(v)))) ** 2)


STATISTICS = ("clipped", "mad")
"""Per-bin variance statistics: :func:`clipped_variance` and :func:`mad_variance`."""


def _weighted_line(m: np.ndarray, v: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Weighted least squares with weights from the line's own prediction."""
    design = np.stack([m, np.ones_like(m)], axis=1)
    floor = 0.05 * np.median(v) + 1e-30
    predicted = np.full_like(v, np.median(v))
    a = b = 0.0
    for _ in range(5):
        w = np.sqrt(n) / np.maximum(predicted, floor)
        (a, b), *_ = np.linalg.lstsq(design * w[:, None], v * w, rcond=None)
        predicted = a * m + b
    return float(a), float(b)


def fit_line(
    means: np.ndarray,
    variances: np.ndarray,
    counts: np.ndarray,
    min_tolerance: float = 0.1,
) -> tuple[float, float, float, np.ndarray]:
    """Fit ``variance = a * mean + b`` robustly, then weight each bin by its precision.

    Bright bins of a night image are mostly lamps and glare: texture inflates
    their variance and saturation cuts it, so a fair share of bins can sit off
    the line. The line is first found by least median of squares (Rousseeuw,
    1984): every line through two bins is tried and the one with the smallest
    median squared relative error ``(measured - predicted) / predicted`` wins.
    That holds as long as half the bins follow the noise model. Bins within
    2.5 robust standard deviations of that line (but at least ``min_tolerance``)
    are the inliers.

    The inliers are then fitted by weighted least squares. A sample variance from
    ``n`` Gaussian values has standard error about ``variance * sqrt(2 / n)``, so
    each bin is weighted by ``n / variance**2``, with the variance taken from the
    line's prediction rather than the measurement, floored at 5 % of the median
    measured variance.

    Args:
        means: Bin means.
        variances: Bin variances.
        counts: Bin sizes.
        min_tolerance: Smallest relative error still counted as an inlier.

    Returns:
        a: Slope.
        b: Intercept; may be negative.
        r2: Unweighted coefficient of determination over the inliers.
        kept: Boolean mask of the inliers.

    Raises:
        ValueError: Fewer than two bins.
    """
    m, v, n = (np.asarray(x, dtype=np.float64) for x in (means, variances, counts))
    if m.size < 2:
        raise ValueError("至少需要兩個亮度區間才能擬合")
    floor = 0.05 * np.median(v) + 1e-30

    def relative_error(a: float, b: float) -> np.ndarray:
        return (v - (a * m + b)) / np.maximum(a * m + b, floor)

    # Every line through two bins, in the order of a nested loop over (i, j > i);
    # argmin keeps the first of equal scores, as a strict "<" in that loop would.
    first, second = np.triu_indices(m.size, 1)
    distinct = m[second] != m[first]
    first, second = first[distinct], second[distinct]
    slopes = (v[second] - v[first]) / (m[second] - m[first])
    intercepts = v[first] - slopes * m[first]
    predicted = slopes[:, None] * m[None, :] + intercepts[:, None]
    scores = np.median(((v[None, :] - predicted) / np.maximum(predicted, floor)) ** 2, axis=1)
    scores = np.where(np.isnan(scores), np.inf, scores)
    if scores.size:
        best = int(np.argmin(scores))
        score, a, b = float(scores[best]), float(slopes[best]), float(intercepts[best])
    else:
        score, a, b = np.inf, 0.0, 0.0
    if not np.isfinite(score):
        a, b = _weighted_line(m, v, n)
        score = float(np.median(relative_error(a, b) ** 2))
    scale = 1.4826 * (1 + 5 / max(m.size - 2, 1)) * np.sqrt(score)
    tolerance = max(2.5 * scale, min_tolerance)
    kept = np.abs(relative_error(a, b)) <= tolerance
    if kept.sum() < 2:
        kept[:] = True
    a, b = _weighted_line(m[kept], v[kept], n[kept])
    refined = np.abs(relative_error(a, b)) <= tolerance
    if refined.sum() >= 2 and not np.array_equal(refined, kept):
        kept = refined
        a, b = _weighted_line(m[kept], v[kept], n[kept])
    residual = v[kept] - (a * m[kept] + b)
    spread = np.sum((v[kept] - v[kept].mean()) ** 2)
    r2 = 1 - float(np.sum(residual**2) / spread) if spread > 0 else 1.0
    return a, b, r2, kept


def estimate_noise(
    channel: np.ndarray,
    window: int = NOISE_WINDOW,
    bins: int = NOISE_BINS,
    min_count: int = NOISE_MIN_COUNT,
    sigma: float = NOISE_CLIP_SIGMA,
    statistic: str = "clipped",
    stride: int = 1,
) -> NoiseFit:
    """Estimate ``(a, b)`` of one linear channel.

    Bins split the box means of usable pixels into equal-count groups between
    their 1st and 99th percentiles. Bins smaller than ``min_count`` are dropped.

    Args:
        channel: 2-D linear image in ``[0, 1]``.
        window: Box size of :func:`box_residual`.
        bins: Number of intensity bins.
        min_count: Smallest bin that is kept, in full-resolution pixels: with
            ``stride`` a bin needs ``min_count // stride**2`` residuals.
        sigma: Cut of :func:`clipped_variance`.
        statistic: Per-bin variance, one of :data:`STATISTICS`.
        stride: Read every ``stride``-th pixel in each direction, starting at
            the top-left one. The box mean still uses every pixel.

    Returns:
        fit: The noise model and the bins behind it.

    Raises:
        ValueError: Fewer than two usable bins, for example an image that is
            almost all saturated; or an unknown ``statistic`` or a ``stride``
            below 1.
    """
    if statistic not in STATISTICS:
        raise ValueError(f"未知的變異數統計量：{statistic}，可用 {STATISTICS}")
    if stride < 1:
        raise ValueError(f"stride 至少是 1：{stride}")
    variance = clipped_variance if statistic == "clipped" else lambda values, _sigma: mad_variance(values)
    min_count = max(1, min_count // stride**2)
    x = np.asarray(channel, dtype=np.float64)
    mean, residual = box_residual(x, window)
    saturated = (x >= 1).astype(np.float64)
    usable = cv2.blur(saturated, (window, window), borderType=cv2.BORDER_REFLECT) == 0
    grid = (slice(None, None, stride), slice(None, None, stride))
    m, r = mean[grid][usable[grid]], residual[grid][usable[grid]]
    if m.size < 2 * min_count:
        raise ValueError(f"可用像素太少：{m.size}")
    low, high = np.quantile(m, [0.01, 0.99])
    edges = np.quantile(m[(m >= low) & (m <= high)], np.linspace(0, 1, bins + 1))
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        inside = (m >= left) & (m < right)
        count = int(inside.sum())
        if count >= min_count:
            rows.append((float(m[inside].mean()), variance(r[inside], sigma), count))
    if len(rows) < 2:
        raise ValueError("可用的亮度區間少於兩個")
    means, variances, counts = (np.array(column) for column in zip(*rows))
    a, b, r2, kept = fit_line(means, variances, counts)
    predicted = np.maximum(a * means[kept] + b, 1e-30)
    error = float(np.median(np.abs(variances[kept] - predicted) / predicted))
    return NoiseFit(
        a=a, b=b, r2=r2, error=error, means=means, variances=variances, counts=counts.astype(np.int64), kept=kept
    )


def estimate_image_noise(linear: np.ndarray, **options: float) -> list[NoiseFit]:
    """Estimate each channel of an ``(H, W, C)`` linear image.

    Args:
        linear: Linear image in ``[0, 1]``, channels last.
        **options: Passed to :func:`estimate_noise`.

    Returns:
        fits: One :class:`NoiseFit` per channel, in channel order.

    Raises:
        ValueError: ``linear`` is not 3-D.
    """
    image = np.asarray(linear)
    if image.ndim != 3:
        raise ValueError(f"需要 (H, W, C) 影像，收到形狀 {image.shape}")
    return [estimate_noise(image[..., c], **options) for c in range(image.shape[2])]
