"""Bilinear resizing of low-resolution parameter maps as two matrix products (#109).

``F.interpolate(..., mode="bilinear")`` is fast forward, but its backward pass
adds every output pixel's gradient into the input with atomics; for a
58 x 90 map upsampled to 928 x 1440 that takes about 0.8 ms per channel on an
RTX 3080, most of a training step of the operators. Bilinear resizing is
separable, ``out = A_h @ x @ A_w.T``, so the same values come from two matrix
products whose backward pass is two more.
"""

from __future__ import annotations

import torch

_CACHE: dict[tuple[int, int, torch.dtype, torch.device], torch.Tensor] = {}


def bilinear_matrix(out_size: int, in_size: int, dtype: torch.dtype = torch.float32,
                    device: torch.device | str = "cpu") -> torch.Tensor:
    """Weights of 1-D bilinear resizing with ``align_corners=False``, as PyTorch computes them.

    Args:
        out_size: Output length.
        in_size: Input length.
        dtype: Matrix dtype.
        device: Matrix device.

    Returns:
        weights: Shape ``(out_size, in_size)``; each row sums to 1.
    """
    key = (out_size, in_size, dtype, torch.device(device))
    if key not in _CACHE:
        _CACHE[key] = _build_matrix(out_size, in_size, dtype, torch.device(device))
    return _CACHE[key]


# Built outside inference mode: a matrix first needed by a validation pass under
# ``torch.inference_mode`` would otherwise be an inference tensor, which training
# cannot save for its backward pass.
@torch.inference_mode(False)
@torch.no_grad()
def _build_matrix(out_size: int, in_size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Uncached :func:`bilinear_matrix`."""
    src = ((torch.arange(out_size, dtype=torch.float64) + 0.5) * (in_size / out_size) - 0.5).clamp_min(0)
    low = src.floor().long().clamp(max=in_size - 1)
    high = (low + 1).clamp(max=in_size - 1)
    frac = src - low
    weights = torch.zeros(out_size, in_size, dtype=torch.float64)
    rows = torch.arange(out_size)
    weights.index_put_((rows, low), 1 - frac, accumulate=True)
    weights.index_put_((rows, high), frac, accumulate=True)
    return weights.to(dtype=dtype, device=device)


def resize_bilinear(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Same as ``F.interpolate(x, size, mode="bilinear", align_corners=False)``, with a fast backward pass.

    Args:
        x: Shape ``(N, C, h, w)``, floating point.
        size: ``(H, W)``.

    Returns:
        resized: Shape ``(N, C, H, W)``.
    """
    height, width = size
    rows = bilinear_matrix(height, x.shape[-2], x.dtype, x.device)
    cols = bilinear_matrix(width, x.shape[-1], x.dtype, x.device)
    # Widen first: fewer multiply-adds when the map is much smaller than the image.
    return rows @ (x @ cols.T)
