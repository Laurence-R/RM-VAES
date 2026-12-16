"""Fixed hyperparameters of the ROD preprocessing (#108-#110, #125).

Changing a value here changes the preprocessing's output; record the reason in
``docs/STATUS.md``.
"""

from __future__ import annotations

RAW_DENOISE_RADIUS = 2
"""Window radius of the ROD denoiser (#108), on the half-resolution Bayer planes (10 x 10 mosaic pixels)."""
RAW_DENOISE_LAMBDA = 1.0
"""Starting value of the learned ``lambda`` in ``eps = lambda * window mean`` (#108), in DN.

ROD's night Bayer noise is ``var = 4.9 * x`` (#102); the guide averages the
four planes, so its noise variance is about ``1.2 * x`` and ``lambda = 1``
starts ``eps`` near the guide's noise variance."""
RAW_DENOISE_FLOOR = 1.0
"""Smallest window mean, in DN, used for ``eps``; keeps ``eps > 0`` in windows clipped to 0."""

TONE_SEGMENTS = 8
"""Segments of the learnable tone curve (#109), equal in log-encoded brightness (each about 4.8x in DN)."""

PREDICTOR_STRIDE = 16
"""Input pixels per cell of the parameter maps (#121): 928 x 1440 planes give 58 x 90 maps."""
PREDICTOR_WIDTH = 16
"""Feature channels of the parameter predictor's convolutions (#121)."""

DETECTOR_STRIDE = 32
"""The detector's largest stride: its input sides are padded to a multiple of it (#125)."""
