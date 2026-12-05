"""LOD dark / normal pairs: the real noise, the camera's white balance, and checks of the inverse ISP.

LOD shot every scene twice from a tripod: a short exposure (``RAW_dark``,
multiplied by the exposure ratio) and a long one (``RAW_normal``, with the
camera's JPEG in ``RGB_normal``). The normal frame of dark frame ``n`` is
``n - 1`` (:func:`normal_id`). Only train pairs may be used for tuning.

Three readings of the same bins separate noise from texture. With ``D`` and
``N`` the noise variances of the dark and the normal frame and ``T`` the
scene's texture left in a box residual, the single-frame readings are
``D + T`` and ``N + T`` and the reading of ``dark - normal`` is ``D + N``,
because the scene cancels. So ``D = (pair + dark - normal) / 2`` per bin,
without a model of the texture or of the exposure ratio (:func:`pair_noise`).

All functions take decoded linear frames, ``(H, W, 3)`` RGB arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from rmvaes.config import NOISE_BINS, NOISE_CLIP_SIGMA, NOISE_MIN_COUNT, NOISE_WINDOW
from rmvaes.encoding import encode
from rmvaes.noise import NoiseFit, box_residual, clipped_variance, fit_line
from rmvaes.unprocess import (
    LUMA_WEIGHTS,
    SATURATED,
    apply_matrix,
    camera_matrices,
    inverse_smoothstep,
    sensor_noise,
    srgb_to_linear,
)

MIN_CORRELATION = 0.98
"""Smallest correlation of the two frames' 9×9 green means for a usable pair."""
GREEN_RATIO = (0.85, 1.15)
"""Range of ``mean(dark G) / mean(normal G)`` over valid pixels for a usable pair."""
MIN_VALID = 0.3
"""Smallest share of valid pixels for a usable pair."""
MOTION_FACTOR = 6.0
"""Pixels whose 9×9 mean differs by more than this many times the median (level-normalized) difference count as moved."""
WB_BLOCK = 16
"""Block size of :func:`camera_white_balance`; LOD's camera JPEGs are a few pixels off the RAW frames."""
WB_NEUTRAL = 0.3
"""Largest ``(max - min) / max`` of a JPEG block's encoded RGB used for the white balance."""
WB_CLIPPED = 0.1
"""Largest share of a block's RAW pixels clipped at 0 used for the white balance."""
WB_MIN_BLOCKS = 30
"""Fewest qualifying blocks for :func:`camera_white_balance` to answer."""


def normal_id(dark_id: str) -> str:
    """Id of the normal frame paired with a dark frame.

    Args:
        dark_id: Id of a ``RAW_dark`` frame.

    Returns:
        id: ``dark_id - 1``.
    """
    return str(int(dark_id) - 1)


@dataclass(frozen=True)
class PairCheck:
    """How well a dark and a normal frame agree.

    Attributes:
        correlation: Correlation of the two frames' 9×9 green means.
        green_ratio: ``mean(dark G) / mean(normal G)`` over valid pixels.
        valid: Share of valid pixels (unsaturated, not moved).
    """

    correlation: float
    green_ratio: float
    valid: float

    @property
    def usable(self) -> bool:
        """Whether the pair passes :data:`MIN_CORRELATION`, :data:`GREEN_RATIO` and :data:`MIN_VALID`."""
        return self.correlation >= MIN_CORRELATION and GREEN_RATIO[0] <= self.green_ratio <= GREEN_RATIO[1] and self.valid >= MIN_VALID


def check_pair(dark: np.ndarray, normal: np.ndarray) -> tuple[PairCheck, np.ndarray]:
    """Check a pair and mark the pixels where the two frames can be compared.

    A pixel is valid when neither frame is saturated within 9×9 of it and the
    two frames' 9×9 green means differ by at most :data:`MOTION_FACTOR` times
    the median difference (moving cars, people, flickering lights), with
    differences divided by the square root of the level, as shot noise grows.

    Args:
        dark: Decoded ``RAW_dark`` frame.
        normal: Decoded ``RAW_normal`` frame of the same scene.

    Returns:
        check: Agreement of the two frames.
        valid: Boolean mask, ``(H, W)``.

    Raises:
        ValueError: The frames differ in shape.
    """
    if dark.shape != normal.shape or dark.ndim != 3:
        raise ValueError(f"暗圖與亮圖的形狀不同：{dark.shape} 與 {normal.shape}")
    green_dark = cv2.blur(dark[..., 1].astype(np.float64), (9, 9))
    green_normal = cv2.blur(normal[..., 1].astype(np.float64), (9, 9))
    correlation = float(np.corrcoef(green_dark.ravel(), green_normal.ravel())[0, 1])
    # Shot noise grows with the level, so the difference is compared in units of sqrt(level).
    difference = np.abs(green_dark - green_normal) / np.sqrt(np.maximum(green_normal, 1e-4))
    still = difference <= MOTION_FACTOR * np.median(difference)
    unsaturated = (dark.max(axis=-1) < SATURATED) & (normal.max(axis=-1) < SATURATED)
    valid = cv2.erode((unsaturated & still).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    green_ratio = float(dark[..., 1][valid].mean() / normal[..., 1][valid].mean()) if valid.any() else float("nan")
    return PairCheck(correlation, green_ratio, float(valid.mean())), valid


def _binned(channel: np.ndarray, edges: np.ndarray, index: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Sigma-clipped variance of a channel's box residual in each bin; NaN for bins under ``NOISE_MIN_COUNT``.

    Bins can be empty: in a dark frame a tenth of the red channel can be exactly
    0, which makes several quantile edges coincide.
    """
    residual = box_residual(channel, NOISE_WINDOW)[1][valid]
    out = np.full(len(edges) - 1, np.nan)
    for k in range(len(edges) - 1):
        inside = residual[index == k]
        if inside.size >= NOISE_MIN_COUNT:
            out[k] = clipped_variance(inside, NOISE_CLIP_SIGMA)
    return out


def level_bins(level: np.ndarray, valid: np.ndarray, bins: int = NOISE_BINS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-count bins of a level map over the valid pixels, like :func:`rmvaes.noise.estimate_noise`.

    Args:
        level: 2-D map of the clean level, usually the normal frame's box mean.
        valid: Boolean mask.
        bins: Number of bins between the 1st and 99th percentiles.

    Returns:
        edges: Bin edges, ``(bins + 1,)``.
        index: Bin of each valid pixel, ``-1`` outside the range.
        means: Mean level of each bin.
    """
    m = level[valid]
    low, high = np.quantile(m, [0.01, 0.99])
    edges = np.quantile(m[(m >= low) & (m <= high)], np.linspace(0, 1, bins + 1))
    index = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, bins - 1)
    index[(m < edges[0]) | (m > edges[-1])] = -1
    means = np.array([m[index == k].mean() if np.any(index == k) else np.nan for k in range(bins)])
    return edges, index, means


@dataclass(frozen=True)
class PairNoise:
    """Noise of one channel of a pair, binned by the normal frame's level.

    Attributes:
        dark: The dark frame's noise without texture, ``(pair + single - normal) / 2``.
        single: The dark frame read alone, as :func:`rmvaes.noise.estimate_noise`
            reads it but on the pair's bins and mask.
        texture: ``single - dark`` per bin: the texture a single-frame reading
            mistakes for noise.
    """

    dark: NoiseFit
    single: NoiseFit
    texture: np.ndarray


def _fit(means: np.ndarray, variances: np.ndarray, counts: np.ndarray) -> NoiseFit:
    keep = np.isfinite(means) & np.isfinite(variances) & (counts >= NOISE_MIN_COUNT)
    m, v, n = means[keep], variances[keep], counts[keep]
    if m.size < 2:
        raise ValueError("可用的亮度區間少於兩個")
    a, b, r2, kept = fit_line(m, v, n)
    predicted = np.maximum(a * m[kept] + b, 1e-30)
    error = float(np.median(np.abs(v[kept] - predicted) / predicted))
    return NoiseFit(a=a, b=b, r2=r2, error=error, means=m, variances=v, counts=n.astype(np.int64), kept=kept)


def pair_noise(dark: np.ndarray, normal: np.ndarray, valid: np.ndarray) -> list[PairNoise]:
    """Noise of each channel of the dark frame, separated from the scene's texture.

    Args:
        dark: Decoded ``RAW_dark`` frame.
        normal: Decoded ``RAW_normal`` frame.
        valid: Mask from :func:`check_pair`.

    Returns:
        noise: One :class:`PairNoise` per channel, LOD's linear domain.

    Raises:
        ValueError: Fewer than two usable bins in a channel.
    """
    dark, normal = (np.asarray(x, dtype=np.float64) for x in (dark, normal))
    out = []
    for c in range(3):
        level = cv2.blur(normal[..., c], (NOISE_WINDOW, NOISE_WINDOW), borderType=cv2.BORDER_REFLECT)
        edges, index, means = level_bins(level, valid)
        counts = np.array([np.sum(index == k) for k in range(len(edges) - 1)])
        pair = _binned(dark[..., c] - normal[..., c], edges, index, valid)
        single = _binned(dark[..., c], edges, index, valid)
        alone = _binned(normal[..., c], edges, index, valid)
        out.append(PairNoise(dark=_fit(means, (pair + single - alone) / 2, counts), single=_fit(means, single, counts),
                             texture=single - (pair + single - alone) / 2))
    return out


def bayer_slope(
    normal: np.ndarray,
    valid: np.ndarray,
    green: NoiseFit,
    iterations: int = 3,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> float:
    """Bayer-domain shot-noise slope that reproduces a dark frame's green noise.

    The normal frame stands in for the clean scene; :func:`rmvaes.unprocess.sensor_noise`
    adds noise with slope ``a``, and ``a`` is scaled until the added noise,
    read on the same bins as ``green``, has the same count-weighted variance.
    The added noise has no texture in it, since the scene cancels.

    Args:
        normal: Decoded ``RAW_normal`` frame.
        valid: Mask from :func:`check_pair`.
        green: ``pair_noise(...)[1].dark``, the target, binned on the same
            frame and mask.
        iterations: Rescaling passes; the variance is nearly linear in ``a``.
        seed: Seed of the simulated noise.
        device: Where to simulate.

    Returns:
        a: Bayer-domain slope, for :class:`rmvaes.unprocess.Conditions`.

    Raises:
        ValueError: The target has no variance.
    """
    level = cv2.blur(np.asarray(normal[..., 1], dtype=np.float64), (NOISE_WINDOW, NOISE_WINDOW), borderType=cv2.BORDER_REFLECT)
    edges, index, means = level_bins(level, valid)
    counts = np.array([np.sum(index == k) for k in range(len(edges) - 1)])
    used = np.isin(means, green.means) & (counts >= NOISE_MIN_COUNT)
    target = float(np.sum(counts[used] * np.interp(means[used], green.means, green.variances)))
    if target <= 0:
        raise ValueError("目標雜訊的變異數不是正的")
    x = torch.from_numpy(np.ascontiguousarray(normal, dtype=np.float32)).permute(2, 0, 1)[None].to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    a = max(green.a, 1e-4)
    for _ in range(iterations):
        simulated = sensor_noise(x, torch.tensor([a], device=device), torch.tensor([0.0], device=device), generator)
        added = simulated[0, 1].double().cpu().numpy() - np.asarray(normal[..., 1], dtype=np.float64)
        variance = _binned(added, edges, index, valid)
        a *= target / float(np.sum(counts[used] * variance[used]))
    return a


def camera_white_balance(normal: np.ndarray, jpeg: np.ndarray, crop: float = 0.1) -> tuple[float, float, float] | None:
    """White-balance gains the camera applied to the normal frame, from its JPEG.

    The JPEG is linearized with the curves :func:`rmvaes.unprocess.unprocess`
    undoes (inverse smoothstep, then sRGB) and taken to camera space with
    ``cam_rgb``; the RAW frame goes there too. Per channel, the median over
    16×16 blocks of their ratio is the gain times an exposure factor that cancels
    against green.

    Only near-grey JPEG blocks are used (:data:`WB_NEUTRAL`): the camera's
    picture style raises saturation, which changes the ratio of coloured blocks
    but not of grey ones, and auto white balance is meant to keep grey grey.
    Blocks with many RAW pixels clipped at 0 are left out too
    (:data:`WB_CLIPPED`): LibRaw clipped negative ``rgb_cam`` results, which
    lifts the mean of a noisy dark block and no longer maps back to camera
    space. On train pairs the answer still moves by 5-7 % with these limits:
    dark blocks read a higher red and a lower blue gain. Blocks with a clipped
    or very dark JPEG channel or a saturated RAW pixel are left out, and so is
    a border of ``crop`` (the camera corrects lens distortion and vignetting in
    its JPEGs).

    Args:
        normal: Decoded ``RAW_normal`` frame.
        jpeg: The camera's JPEG of it, ``(H, W, 3)`` RGB in ``[0, 1]``, same size.
        crop: Share of each side left out.

    Returns:
        wb: ``(R, 1, B)`` gains as in :class:`rmvaes.unprocess.Conditions`, or
        ``None`` when fewer than :data:`WB_MIN_BLOCKS` blocks qualify.
    """
    height, width = normal.shape[:2]
    rows, cols = slice(int(height * crop), height - int(height * crop)), slice(int(width * crop), width - int(width * crop))
    cam_rgb, _ = camera_matrices()

    def blocks(x: np.ndarray) -> np.ndarray:
        h, w = x.shape[0] // WB_BLOCK * WB_BLOCK, x.shape[1] // WB_BLOCK * WB_BLOCK
        return x[:h, :w].reshape(h // WB_BLOCK, WB_BLOCK, w // WB_BLOCK, WB_BLOCK, -1).mean(axis=(1, 3)).reshape(h // WB_BLOCK * (w // WB_BLOCK), -1)

    raw = np.asarray(normal[rows, cols], dtype=np.float64)
    picture = np.asarray(jpeg[rows, cols], dtype=np.float64)
    saturated = blocks((raw.max(axis=-1, keepdims=True) >= SATURATED).astype(np.float64))[:, 0] > 0
    clipped = blocks((raw.min(axis=-1, keepdims=True) <= 0).astype(np.float64))[:, 0]
    raw_cam = blocks(raw) @ cam_rgb.T
    encoded = blocks(picture)
    neutral = encoded.max(axis=1) - encoded.min(axis=1) <= WB_NEUTRAL * encoded.max(axis=1)
    ok = (~saturated & (clipped <= WB_CLIPPED) & neutral & (encoded.max(axis=1) < 0.9) & (encoded.min(axis=1) > 0.05)
          & (raw_cam.min(axis=1) > 0))
    if ok.sum() < WB_MIN_BLOCKS:
        return None
    linear = srgb_to_linear(inverse_smoothstep(torch.from_numpy(encoded[ok]))).numpy() @ cam_rgb.T
    gains = np.median(linear / raw_cam[ok], axis=0)
    return float(gains[0] / gains[1]), 1.0, float(gains[2] / gains[1])


def luminance_quantiles(linear: np.ndarray | torch.Tensor, quantiles: tuple[float, ...]) -> np.ndarray:
    """Quantiles of the BT.709-encoded Rec. 709 luminance of one frame.

    Args:
        linear: ``(H, W, 3)`` array or ``(3, H, W)`` tensor, linear RGB.
        quantiles: Percentiles, 0 to 100.

    Returns:
        values: One encoded value per percentile.
    """
    if isinstance(linear, torch.Tensor):
        luminance = apply_matrix(linear[None].double(), np.array([LUMA_WEIGHTS] * 3))[0, 0].cpu().numpy()
    else:
        luminance = np.asarray(linear, dtype=np.float64) @ np.array(LUMA_WEIGHTS)
    return np.percentile(encode(np.clip(luminance, 0.0, 1.0)), quantiles)


def simulated_noise_ratio(
    normal: np.ndarray,
    valid: np.ndarray,
    noise: list[PairNoise],
    a: float,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """How strong the simulated noise is against the real one, per channel.

    Adds noise of slope ``a`` to the normal frame with
    :func:`rmvaes.unprocess.sensor_noise` and reads it on the bins of ``noise``.
    Green matches by construction when ``a`` comes from :func:`bayer_slope`;
    red and blue show how well the demosaic and the colour matrix carry the
    noise into LOD's channels.

    Args:
        normal: Decoded ``RAW_normal`` frame.
        valid: Mask from :func:`check_pair`.
        noise: From :func:`pair_noise`.
        a: Bayer-domain slope.
        seed: Seed of the simulated noise.
        device: Where to simulate.

    Returns:
        ratio: Count-weighted variance, simulated over real, ``(2, 3)``: row 0
        over all bins, row 1 over the bins above the median level. The normal
        frame was clipped at 0 too, so where a channel's true value is below 0
        it stands in with 0, and the simulated noise there survives clipping
        more than the real one did; the upper bins are free of that.
        :func:`rmvaes.unprocess.unprocess` keeps negative values until the
        noise is added, so synthetic images do not share the problem.
    """
    normal = np.asarray(normal, dtype=np.float64)
    x = torch.from_numpy(np.ascontiguousarray(normal, dtype=np.float32)).permute(2, 0, 1)[None].to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    simulated = sensor_noise(x, torch.tensor([a], device=device), torch.tensor([0.0], device=device), generator)
    added = simulated[0].permute(1, 2, 0).double().cpu().numpy() - normal
    ratio = np.full((2, 3), np.nan)
    for c in range(3):
        level = cv2.blur(normal[..., c], (NOISE_WINDOW, NOISE_WINDOW), borderType=cv2.BORDER_REFLECT)
        edges, index, means = level_bins(level, valid)
        counts = np.array([np.sum(index == k) for k in range(len(edges) - 1)])
        simulated_variance = _binned(added[..., c], edges, index, valid)
        used = np.isin(means, noise[c].dark.means) & (counts >= NOISE_MIN_COUNT) & np.isfinite(simulated_variance)
        real = np.interp(means, noise[c].dark.means, noise[c].dark.variances)
        upper = used & (means > np.median(level[valid]))
        for row, chosen in enumerate((used, upper)):
            if chosen.any():
                ratio[row, c] = np.sum(counts[chosen] * simulated_variance[chosen]) / np.sum(counts[chosen] * real[chosen])
    return ratio
