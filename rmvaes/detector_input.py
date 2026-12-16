"""Store ROD half-resolution RGB losslessly in 16-bit PNG and turn it into detector input (#103).

Storage. Each frame is kept as linear camera RGB at half resolution (one pixel
per Bayer cell: R, mean of the two greens, B; :func:`half_rgb_dn`), in sensor
units (DN, black level already 0). Linear 24-bit values do not fit a 16-bit
PNG: dividing by the white level would put every night object (50-2000 DN)
below one code. The PNG holds ``round(16 * sqrt(DN))`` instead
(:func:`encode_sqrt`), which reaches 63,981 at the white level. The square
root follows the noise (#102: night variance about 4.9 DN per DN), so the
rounding error stays far below it: a code step is ``sqrt(DN) / 8`` DN, its
standard deviation ``sqrt(DN) / 28``, about 1.6% of the noise's
``2.2 * sqrt(DN)``.

Input. ultralytics-hbd hands the detector the PNG divided by 65535; the
trainer and validator then call :func:`detector_input`, which undoes the
square root in float32 and applies one of the fixed transforms of
:data:`TRANSFORMS`. Decoding must stay in float32: squared codes reach 16.7M,
beyond float16. The transformed values are in ``[0, 1]``; in float16 the
linear transform still resolves 1 DN (2**-24 is float16's smallest step).
"""

from __future__ import annotations

import math

import numpy as np
import torch

SQRT_SCALE = 16.0
"""PNG code per square-root DN: ``code = round(SQRT_SCALE * sqrt(DN))``."""

CODE_MAX = 65535.0
"""Largest 16-bit code; ultralytics-hbd divides by it."""

FULL_SCALE = float(2**24 - 1)
"""Largest 24-bit sample; the linear transform divides by it, the same for day and night."""

LOG_KNEE = 64.0
"""DN where the log transform bends from linear to logarithmic."""

TRANSFORMS = ("linear", "log")
"""Fixed detector inputs of the #103 baselines.

``linear``: ``DN / FULL_SCALE``, no preprocessing. ``log``: ``log1p(DN / k) / log1p(FULL_SCALE / k)``
with ``k = LOG_KNEE``, a simple fixed tone curve.
"""


def half_rgb_dn(mosaic: np.ndarray) -> np.ndarray:
    """Linear camera RGB at half resolution, in DN.

    Args:
        mosaic: RGGB mosaic from :func:`rmvaes.datasets.rod.decode_mosaic`, shape ``(H, W)`` with even sides.

    Returns:
        rgb: ``float32`` array of shape ``(H / 2, W / 2, 3)``, channels R, G, B; the green is the mean of the
        cell's two greens.

    Raises:
        ValueError: A side is odd.
    """
    if mosaic.ndim != 2 or mosaic.shape[0] % 2 or mosaic.shape[1] % 2:
        raise ValueError(f"馬賽克的兩邊都必須是偶數，收到 {mosaic.shape}")
    m = mosaic.astype(np.float64)
    green = (m[0::2, 1::2] + m[1::2, 0::2]) / 2
    return np.stack([m[0::2, 0::2], green, m[1::2, 1::2]], axis=-1).astype(np.float32)


BAYER_ORDER = ("R", "Gr", "Gb", "B")
"""Channel order of :func:`bayer_planes_dn`: the RGGB cell read row by row."""


def bayer_planes_dn(mosaic: np.ndarray) -> np.ndarray:
    """The four Bayer planes at half resolution, in DN, for the learnable preprocessing (#110).

    Args:
        mosaic: RGGB mosaic from :func:`rmvaes.datasets.rod.decode_mosaic`, shape ``(H, W)`` with even sides.

    Returns:
        planes: ``float32`` array of shape ``(H / 2, W / 2, 4)``, channels in :data:`BAYER_ORDER`; integer DN up
        to 2**24 are exact in float32.

    Raises:
        ValueError: A side is odd.
    """
    if mosaic.ndim != 2 or mosaic.shape[0] % 2 or mosaic.shape[1] % 2:
        raise ValueError(f"馬賽克的兩邊都必須是偶數，收到 {mosaic.shape}")
    return np.stack([mosaic[0::2, 0::2], mosaic[0::2, 1::2], mosaic[1::2, 0::2], mosaic[1::2, 1::2]],
                    axis=-1).astype(np.float32)


def encode_sqrt(dn: np.ndarray) -> np.ndarray:
    """Square-root code for a 16-bit PNG.

    Args:
        dn: Non-negative linear values in DN, any shape.

    Returns:
        codes: ``uint16`` array of the same shape, ``round(SQRT_SCALE * sqrt(dn))``.

    Raises:
        ValueError: A value is negative or its code exceeds 65535.
    """
    dn = np.asarray(dn, dtype=np.float64)
    if dn.size and dn.min() < 0:
        raise ValueError("線性值不能是負的")
    codes = np.rint(SQRT_SCALE * np.sqrt(dn))
    if codes.size and codes.max() > CODE_MAX:
        raise ValueError(f"數值太大，平方根編碼超過 16-bit：{dn.max():.0f} DN")
    return codes.astype(np.uint16)


def decode_sqrt(scaled: torch.Tensor) -> torch.Tensor:
    """Linear DN from PNG codes divided by 65535.

    Args:
        scaled: Codes over 65535, as ultralytics-hbd delivers them; any dtype.

    Returns:
        dn: ``float32`` linear values in DN, same shape.
    """
    root = scaled.float() * (CODE_MAX / SQRT_SCALE)
    return root * root


def detector_input(scaled: torch.Tensor, transform: str) -> torch.Tensor:
    """Detector input from PNG codes divided by 65535.

    Args:
        scaled: Codes over 65535, shape ``(N, 3, H, W)``; float16 or float32.
        transform: One of :data:`TRANSFORMS`.

    Returns:
        image: Same dtype and shape as ``scaled``, values in ``[0, 1]``.

    Raises:
        ValueError: ``transform`` is unknown.
    """
    dn = decode_sqrt(scaled)
    if transform == "linear":
        out = dn / FULL_SCALE
    elif transform == "log":
        out = torch.log1p(dn / LOG_KNEE) / math.log1p(FULL_SCALE / LOG_KNEE)
    else:
        raise ValueError(f"未知的輸入轉換：{transform}，可用的是 {TRANSFORMS}")
    return out.clamp(0.0, 1.0).to(scaled.dtype)
