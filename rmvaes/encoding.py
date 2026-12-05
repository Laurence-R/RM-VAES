"""The tone curve of the LOD ``RAW_dark`` images, and its inverse.

LOD's ``raw2rawrgb/read_RAW.py`` subtracts the black level, scales the dark
frame by the exposure ratio, and writes 16-bit PNGs with ``rawpy.postprocess``
without setting ``gamma``. rawpy then applies LibRaw's default curve, a power of
``1 / 2.222`` with a linear toe of slope 4.5 (close to BT.709). The files are
therefore not linear: noise variance only follows ``a * x + b`` after
:func:`decode`.

The constants follow LibRaw's ``gamma_curve``: the toe and the power segment
meet with equal value and slope. With ``no_auto_bright`` the curve spans the
full 16-bit range, so a file value divided by 65535 is the curve's output.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from rmvaes.config import LIBRAW_GAMMA


@dataclass(frozen=True)
class GammaCurve:
    """LibRaw's two-segment tone curve.

    ``encoded = slope * x`` below ``toe``, else
    ``(1 + offset) * x ** power - offset``.

    Attributes:
        power: Exponent of the power segment.
        slope: Gain of the linear toe.
        toe: Linear value where the segments meet.
        offset: Offset of the power segment.
    """

    power: float
    slope: float
    toe: float
    offset: float

    @property
    def toe_encoded(self) -> float:
        """Encoded value where the segments meet."""
        return self.toe * self.slope


@lru_cache(maxsize=8)
def libraw_curve(power: float = LIBRAW_GAMMA[0], slope: float = LIBRAW_GAMMA[1]) -> GammaCurve:
    """Solve the segment junction the way LibRaw's ``gamma_curve`` does.

    LibRaw bisects 48 times for the encoded junction ``g`` where the two
    segments touch, then sets ``toe = g / slope`` and ``offset = g * (1 / power - 1)``.

    Args:
        power: Exponent of the power segment, ``1 / 2.222`` for rawpy's default.
        slope: Gain of the linear toe, ``4.5`` for rawpy's default.

    Returns:
        curve: The solved curve.

    Raises:
        ValueError: The parameters do not describe a curve with a toe
            (LibRaw needs ``(slope - 1) * (power - 1) <= 0`` and ``power > 0``).
    """
    if power <= 0 or slope <= 0 or (slope - 1) * (power - 1) > 0:
        raise ValueError(f"無法建立 gamma 曲線：power={power}、slope={slope}")
    bounds = [0.0, 0.0]
    bounds[int(slope >= 1)] = 1.0
    junction = 0.0
    for _ in range(48):
        junction = (bounds[0] + bounds[1]) / 2
        upper = ((junction / slope) ** -power - 1) / power - 1 / junction > -1
        bounds[int(upper)] = junction
    return GammaCurve(power=power, slope=slope, toe=junction / slope, offset=junction * (1 / power - 1))


def encode(linear: np.ndarray, curve: GammaCurve | None = None) -> np.ndarray:
    """Apply the tone curve. Values are clipped to ``[0, 1]`` first, as LibRaw's table does.

    Args:
        linear: Linear values, any shape.
        curve: Curve to apply. Defaults to :func:`libraw_curve`.

    Returns:
        encoded: Array of the same shape in ``[0, 1]``.
    """
    curve = curve or libraw_curve()
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    power_part = (1 + curve.offset) * np.power(np.maximum(x, curve.toe), curve.power) - curve.offset
    return np.where(x < curve.toe, x * curve.slope, power_part)


def decode(encoded: np.ndarray, curve: GammaCurve | None = None) -> np.ndarray:
    """Invert the tone curve, returning linear values.

    Args:
        encoded: Encoded values in ``[0, 1]``, for example a ``RAW_dark`` PNG divided by 65535.
        curve: Curve to invert. Defaults to :func:`libraw_curve`.

    Returns:
        linear: Array of the same shape in ``[0, 1]``.
    """
    curve = curve or libraw_curve()
    y = np.clip(np.asarray(encoded, dtype=np.float64), 0.0, 1.0)
    power_part = np.power((np.maximum(y, curve.toe_encoded) + curve.offset) / (1 + curve.offset), 1 / curve.power)
    return np.where(y < curve.toe_encoded, y / curve.slope, power_part)


def encode_tensor(linear: torch.Tensor, curve: GammaCurve | None = None) -> torch.Tensor:
    """:func:`encode` for torch tensors, on any device.

    Args:
        linear: Linear values, any shape.
        curve: Curve to apply. Defaults to :func:`libraw_curve`.

    Returns:
        encoded: Tensor of the same shape and dtype in ``[0, 1]``.
    """
    curve = curve or libraw_curve()
    x = linear.clamp(0.0, 1.0)
    power_part = (1 + curve.offset) * x.clamp_min(curve.toe).pow(curve.power) - curve.offset
    return torch.where(x < curve.toe, x * curve.slope, power_part)


def decode_tensor(encoded: torch.Tensor, curve: GammaCurve | None = None) -> torch.Tensor:
    """:func:`decode` for torch tensors, on any device.

    Args:
        encoded: Encoded values in ``[0, 1]``, any shape.
        curve: Curve to invert. Defaults to :func:`libraw_curve`.

    Returns:
        linear: Tensor of the same shape and dtype in ``[0, 1]``.
    """
    curve = curve or libraw_curve()
    y = encoded.clamp(0.0, 1.0)
    power_part = ((y.clamp_min(curve.toe_encoded) + curve.offset) / (1 + curve.offset)).pow(1 / curve.power)
    return torch.where(y < curve.toe_encoded, y / curve.slope, power_part)
