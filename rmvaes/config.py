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
LOD_CAM_XYZ = (0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348)
"""LibRaw's ``adobe_coeff`` for the Canon EOS 5D Mark IV that shot LOD (XYZ to camera, row-major)."""
LOD_DOWNSCALE = 5.6
"""LOD's frames were converted at the sensor's 6720×4480, then shrunk to 1200×800 with
``cv2.resize``'s default bilinear (``INTER_LINEAR``, no antialiasing)."""
NOISE_WINDOW = 9
"""Box size whose mean is subtracted to leave the noise residual."""
NOISE_BINS = 16
"""Intensity bins of the variance-versus-mean curve."""
NOISE_CLIP_SIGMA = 4.0
"""Residuals beyond this many robust standard deviations are treated as edges, not noise."""
NOISE_MIN_COUNT = 2000
"""Fewest residuals a bin needs to enter the fit (full-resolution pixels; see ``NOISE_STRIDE``)."""
NOISE_STRIDE = 2
"""The pipeline's fast estimate (:func:`rmvaes.noise_gpu.estimate_noise_fast`) reads every
``NOISE_STRIDE``-th residual in each direction and takes the MAD of each bin (#59)."""
NOISE_MAX_ERROR = 0.2
"""Largest fit error (median relative error of the kept bins) of a usable channel fit.

On LOD train the error has median 0.023 and p95 0.157; above 0.2 (3.7 % of the
channels, nearly all R) the fit has collapsed, typically on a channel with many
pixels clipped at 0 and a large saturated area, whose bins measure almost no
variance (#43)."""

DENOISE_RADIUS = 2
"""Guided-filter window radius of the denoiser; best on LOD train pairs (#52, was 3 from simulation)."""
DENOISE_EPS = 1.0
"""Guided-filter regularization, in units of the stabilized noise variance; best on LOD train pairs (#52, was 2)."""

RAW_DENOISE_RADIUS = 2
"""Window radius of the ROD denoiser (#108), on the half-resolution Bayer planes (10 x 10 mosaic pixels)."""
RAW_DENOISE_LAMBDA = 1.0
"""Starting value of the learned ``lambda`` in ``eps = lambda * window mean`` (#108), in DN.

ROD's night Bayer noise is ``var = 4.9 * x`` (#102); the guide averages the
four planes, so its noise variance is about ``1.2 * x`` and ``lambda = 1``
starts ``eps`` near the guide's noise variance."""
RAW_DENOISE_FLOOR = 1.0
"""Smallest window mean, in DN, used for ``eps``; keeps ``eps > 0`` in windows clipped to 0."""

PROTECT_CONF = 0.1
"""Confidence above which a protector candidate's mask joins the object mask (#57).

Low on purpose: protection wants recall, and protecting a false object only
leaves that patch without CLAHE."""
PROTECT_MAX_OBJECTS = 64
"""Most confident candidates whose masks are built; the engine returns them sorted.
On LOD val at most 30 candidates pass ``PROTECT_CONF`` in a frame."""

OTSU_BINS = 1024
"""Histogram bins of the Otsu threshold on encoded luminance, the segmenter's ablation (#58)."""

HBD_CLAHE_BINS = 4096
"""Histogram bins of the high-bit-depth CLAHE, spread evenly along its axis."""
HBD_CLAHE_AXIS = "bt709"
"""Axis of the HBD CLAHE histogram: ``"bt709"`` (encoded luminance) or ``"log2"``."""
HBD_CLAHE_LOG2_MIN = -16.0
"""Darkest luminance of the ``"log2"`` axis; darker pixels share the first bin."""

TONE_SEGMENTS = 8
"""Segments of the learnable tone curve (#109), equal in log-encoded brightness (each about 4.8x in DN)."""

PREDICTOR_STRIDE = 16
"""Input pixels per cell of the parameter maps (#121): 928 x 1440 planes give 58 x 90 maps."""
PREDICTOR_WIDTH = 16
"""Feature channels of the parameter predictor's convolutions (#121)."""

DETECTOR_STRIDE = 32
"""The detector's largest stride: its input sides are padded to a multiple of it (#125)."""
