"""High-bit-depth CLAHE on linear images, in PyTorch.

Kornia's CLAHE quantizes its input to 256 levels, so its output has 8-bit
precision and a dark input collapses to a few levels. This version keeps the
whole computation in float:

1. Luminance ``L`` of the linear RGB input is placed on an axis from 0 to 1,
   cut into ``bins`` equal bins. The axis is either the BT.709 encoding of
   ``L`` (``"bt709"``, the perceptual axis classic CLAHE works on) or log2
   ``L`` between ``2**log2_min`` and 1 (``"log2"``).
2. Each tile of a ``grid`` builds its histogram, clips it at
   ``clip_limit * pixels / bins`` and spreads the excess evenly over all bins,
   the OpenCV rule. The mapping's slope therefore never exceeds ``clip_limit``
   times the identity, whatever ``bins`` is.
3. The tile's CDF is interpolated linearly inside each bin, and the four
   nearest tiles are blended bilinearly, so the mapping is continuous.
4. The CDF value is placed back on the same axis and turned into linear
   luminance. RGB is scaled by ``L_out / L``, which keeps chromaticity.

Because the output lives on the input's axis, a histogram whose excess fills
every bin evenly maps each pixel to itself: a ``clip_limit`` near 0 returns the
input, and larger values move towards full histogram equalization on the axis.

Which axis: equalizing log luminance gives every stop the same share of
pixels. A linear night image has a long, sparse dark tail of noise, so the
median pixel is pushed down and the image gets darker. On the BT.709 axis a
dark image's histogram crowds the low end and equalization lifts it, as the
old 8-bit CLAHE did; that is the default.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from rmvaes.config import CLAHE_CLIP_LIMIT, CLAHE_GRID_SIZE, HBD_CLAHE_AXIS, HBD_CLAHE_BINS, HBD_CLAHE_LOG2_MIN
from rmvaes.encoding import decode_tensor, encode_tensor

LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
"""Rec. 709 luminance weights for linear RGB."""


def luminance(linear: torch.Tensor) -> torch.Tensor:
    """Rec. 709 luminance of a linear RGB batch.

    Args:
        linear: Tensor of shape ``(N, 3, H, W)``.

    Returns:
        lum: Tensor of shape ``(N, 1, H, W)``.
    """
    weights = torch.tensor(LUMA_WEIGHTS, dtype=linear.dtype, device=linear.device).view(1, 3, 1, 1)
    return (linear * weights).sum(dim=1, keepdim=True)


def _tile_cdfs(position: torch.Tensor, grid: tuple[int, int], bins: int, clip_limit: float) -> torch.Tensor:
    """Clipped, redistributed CDF of every tile.

    Args:
        position: Bin coordinate in ``[0, bins]``, shape ``(N, 1, H, W)``.
        grid: Tiles ``(rows, cols)``.
        bins: Histogram bins.
        clip_limit: CLAHE clip limit; ``<= 0`` turns clipping off.

    Returns:
        cdf: Shape ``(N, rows * cols, bins + 1)``; ``cdf[..., k]`` is the share of
        the tile below bin edge ``k``, from 0 to 1.
    """
    n, _, height, width = position.shape
    rows, cols = grid
    tile_h, tile_w = math.ceil(height / rows), math.ceil(width / cols)
    pad_h, pad_w = tile_h * rows - height, tile_w * cols - width
    if pad_h or pad_w:
        position = F.pad(position, (0, pad_w, 0, pad_h), mode="reflect")
    index = position.floor().long().clamp(0, bins - 1)
    tiles = index.view(n, rows, tile_h, cols, tile_w).permute(0, 1, 3, 2, 4).reshape(n, rows * cols, tile_h * tile_w)
    pixels = tile_h * tile_w
    hist = torch.zeros(n, rows * cols, bins, dtype=position.dtype, device=position.device)
    hist.scatter_add_(2, tiles, torch.ones_like(tiles, dtype=position.dtype))
    if clip_limit > 0:
        clip = clip_limit * pixels / bins
        excess = (hist - clip).clamp_min(0).sum(dim=2, keepdim=True)
        hist = hist.clamp_max(clip) + excess / bins
    cdf = torch.cumsum(hist, dim=2) / pixels
    return torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=2)


def _neighbours(size: int, tiles: int, tile: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lower tile, upper tile and blend weight of every row (or column).

    Tile centres sit at ``(i + 0.5) * tile``; pixels outside the outermost
    centres use the outermost tile alone.

    Args:
        size: Image height (or width) in pixels.
        tiles: Tiles along that axis.
        tile: Tile height (or width) in pixels.
        device: Device of the returned tensors.

    Returns:
        low: Index of the tile before the pixel.
        high: Index of the tile after it.
        weight: Weight of ``high``.
    """
    coord = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / tile - 0.5
    base = coord.floor()
    weight = coord - base
    low = base.long().clamp(0, tiles - 1)
    high = (base.long() + 1).clamp(0, tiles - 1)
    return low, high, weight


def clahe_hbd(
    linear: torch.Tensor,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    grid: tuple[int, int] = CLAHE_GRID_SIZE,
    bins: int = HBD_CLAHE_BINS,
    axis: str = HBD_CLAHE_AXIS,
    log2_min: float = HBD_CLAHE_LOG2_MIN,
) -> torch.Tensor:
    """CLAHE on the luminance of a linear RGB batch, with float output.

    Args:
        linear: Linear RGB, shape ``(N, 3, H, W)``, float in ``[0, 1]``.
        clip_limit: Largest slope of the mapping relative to the identity
            (OpenCV's meaning). ``<= 0`` turns clipping off (plain adaptive
            equalization); values near 0 return the input.
        grid: Tiles ``(rows, cols)``; each tile must be at least 2 pixels on a side.
        bins: Histogram bins along the axis.
        axis: ``"bt709"`` (encoded luminance) or ``"log2"``.
        log2_min: Darkest luminance resolved on the ``"log2"`` axis. Darker
            pixels keep their colour.

    Returns:
        enhanced: Linear RGB of the same shape, in ``[0, 1]``.

    Raises:
        ValueError: ``linear`` is not ``(N, 3, H, W)``, ``axis`` is unknown, or
            ``log2_min`` is not negative.
    """
    if linear.dim() != 4 or linear.shape[1] != 3:
        raise ValueError(f"需要 (N, 3, H, W) 的影像，收到 {tuple(linear.shape)}")
    if axis not in ("bt709", "log2"):
        raise ValueError(f"未知的 axis：{axis}")
    if log2_min >= 0:
        raise ValueError(f"log2_min 必須小於 0：{log2_min}")
    x = linear.float().clamp(0.0, 1.0)
    if axis == "log2":
        lum = luminance(x).clamp_min(2.0**log2_min)
        position = ((torch.log2(lum) - log2_min) / -log2_min).clamp(0.0, 1.0) * bins
    else:
        lum = luminance(x).clamp_min(1e-12)
        position = encode_tensor(lum) * bins
    cdf = _tile_cdfs(position, grid, bins, clip_limit)

    n, _, height, width = x.shape
    rows, cols = grid
    tile_h, tile_w = math.ceil(height / rows), math.ceil(width / cols)
    top, bottom, wy = _neighbours(height, rows, tile_h, x.device)
    left, right, wx = _neighbours(width, cols, tile_w, x.device)

    k = position.floor().clamp(0, bins - 1)
    frac = (position - k).flatten(1)
    k = k.long().flatten(1)
    flat = cdf.reshape(n, -1)

    def mapped(row_tiles: torch.Tensor, col_tiles: torch.Tensor) -> torch.Tensor:
        tile = (row_tiles[:, None] * cols + col_tiles[None, :]).flatten()
        start = (tile * (bins + 1))[None, :] + k
        lower = torch.gather(flat, 1, start)
        upper = torch.gather(flat, 1, start + 1)
        return lower + frac * (upper - lower)

    wy2 = wy[:, None].expand(height, width).flatten()
    wx2 = wx[None, :].expand(height, width).flatten()
    share = (
        (1 - wy2) * ((1 - wx2) * mapped(top, left) + wx2 * mapped(top, right))
        + wy2 * ((1 - wx2) * mapped(bottom, left) + wx2 * mapped(bottom, right))
    ).view(n, 1, height, width)
    lum_out = torch.exp2(log2_min + share * -log2_min) if axis == "log2" else decode_tensor(share)
    return (x * (lum_out / lum)).clamp(0.0, 1.0)
