"""Fixed hyperparameters of the L-R pipeline reported in the paper.

Changing any pipeline value here changes every output image. Re-run the
regression check described in ``CLAUDE.md`` before committing such a change.
"""

from __future__ import annotations

CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (16, 16)
MASK_BLUR_SIGMA = 7.0
SEGMENTER_IMGSZ = 640
SEGMENTER_STRIDE = 32
CHUNK_SIZE = 32
REALTIME_BUDGET_MS = 30.0

# --- Input encoding and noise model (new HBD pipeline) ---

LIBRAW_GAMMA = (1 / 2.222, 4.5)
"""Power and toe slope of the curve LibRaw applies to LOD ``RAW_dark`` (rawpy's default gamma)."""
NOISE_WINDOW = 9
"""Box size whose mean is subtracted to leave the noise residual."""
NOISE_BINS = 16
"""Intensity bins of the variance-versus-mean curve."""
NOISE_CLIP_SIGMA = 4.0
"""Residuals beyond this many robust standard deviations are treated as edges, not noise."""
NOISE_MIN_COUNT = 2000
"""Fewest residuals a bin needs to enter the fit."""
