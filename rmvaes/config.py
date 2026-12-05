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
