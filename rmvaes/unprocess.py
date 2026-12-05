"""Inverse ISP: turn 8-bit sRGB photos into images that look like LOD ``RAW_dark``.

LOD's ``RAW_dark`` files come from a Canon EOS 5D Mark IV through LibRaw with
``user_wb=[1, 1, 1, 1]`` (:mod:`rmvaes.encoding`): black-subtracted Bayer data
times the exposure ratio, demosaiced, converted with LibRaw's camera-to-sRGB
matrix ``rgb_cam`` without white balance, then BT.709-encoded. In linear terms an
LOD pixel is ``rgb_cam @ raw``.

A white-balanced photo is mapped into the same space, following Brooks et al.
2019 ("Unprocessing Images for Learned Raw Denoising"):

1. Undo the display encoding: inverse smoothstep tone curve, then the sRGB curve.
2. Into camera space: ``cam_rgb @ s`` is the camera's response balanced for
   D65; dividing by the white-balance gains ``wb`` of the scene's illuminant
   undoes the balancing. Without white balance the image turns green, as LOD does.
3. Scale the exposure so the image is as bright as an LOD frame.
4. At the sensor's resolution (LOD shrank its frames 5.6× afterwards), mosaic
   to an RGGB Bayer pattern and add Poisson-Gaussian noise there: the sensor
   has one gain, so one ``a`` per image. Clip to ``[0, 1]``, as LOD clipped
   after subtracting the black level.
5. Demosaic like LibRaw's AHD (directional green, colour differences; see
   :func:`demosaic`), apply ``rgb_cam``, clip to ``[0, 1]``,
   and shrink back with bilinear interpolation, as LOD's ``cv2.resize`` did.

The tone curve and the white balance were checked against LOD's own camera
JPEGs (``RGB_normal`` against ``RAW_normal``, #52): the smoothstep curve
reproduces the RAW frames' luminance quantiles up to the 75th percentile within
0.002 (encoded), while the sRGB curve alone misses by 0.02 to 0.08. Highlights
clipped in an 8-bit JPEG cannot be recovered: the 99th percentile comes out
about 0.1 low.

The result is linear; :func:`rmvaes.encoding.encode_tensor` turns it into the
file encoding. ``cam_rgb`` is derived from LibRaw's ``adobe_coeff`` table the way
LibRaw's ``cam_xyz_coeff`` does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from rmvaes.config import LOD_CAM_XYZ, LOD_DOWNSCALE
from rmvaes.denoise import box_mean, denoise, noise_params
from rmvaes.encoding import encode_tensor
from rmvaes.noise import NoiseFit, estimate_image_noise, estimate_noise

SRGB_TO_XYZ = np.array(
    [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]]
)
"""LibRaw's ``xyz_rgb``: linear sRGB (D65) to CIE XYZ."""

LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)

DEMOSAIC = "directional"
"""Default of :func:`demosaic`, used by :func:`sensor_noise`."""


@lru_cache(maxsize=4)
def camera_matrices(cam_xyz: tuple[float, ...] = LOD_CAM_XYZ) -> tuple[np.ndarray, np.ndarray]:
    """LibRaw's colour matrices for a camera.

    Args:
        cam_xyz: The camera's ``adobe_coeff`` entry, nine numbers row-major,
            already divided by 10000.

    Returns:
        cam_rgb: Linear sRGB to camera space, rows normalized to sum to 1 (so
            sRGB white maps to camera ``(1, 1, 1)``, the D65-balanced response).
        rgb_cam: Its inverse, camera space to linear sRGB.
    """
    cam_rgb = np.asarray(cam_xyz, dtype=np.float64).reshape(3, 3) @ SRGB_TO_XYZ
    cam_rgb = cam_rgb / cam_rgb.sum(axis=1, keepdims=True)
    return cam_rgb, np.linalg.inv(cam_rgb)


def _matrix(m: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(m, dtype=like.dtype, device=like.device)


def apply_matrix(x: torch.Tensor, m: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Multiply every pixel of ``(N, 3, H, W)`` by a ``3×3`` matrix (or ``(N, 3, 3)`` matrices).

    Args:
        x: Images.
        m: Matrix applied as ``m @ pixel``.

    Returns:
        y: Same shape as ``x``.
    """
    m = _matrix(m, x) if isinstance(m, np.ndarray) else m.to(x)
    equation = "ncd,ndhw->nchw" if m.dim() == 3 else "cd,ndhw->nchw"
    return torch.einsum(equation, m, x)


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    """Inverse sRGB transfer curve (IEC 61966-2-1).

    Args:
        srgb: Encoded values in ``[0, 1]``.

    Returns:
        linear: Linear values in ``[0, 1]``.
    """
    srgb = srgb.clamp(0.0, 1.0)
    return torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    """The global tone curve Brooks et al. assume, ``3x² − 2x³``."""
    x = x.clamp(0.0, 1.0)
    return x * x * (3 - 2 * x)


def inverse_smoothstep(y: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`smoothstep` on ``[0, 1]``."""
    y = y.clamp(0.0, 1.0)
    return 0.5 - torch.sin(torch.asin(1.0 - 2.0 * y) / 3.0)


def bayer_masks(height: int, width: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """RGGB masks, shape ``(1, 3, H, W)``: R at even rows and columns, B at odd ones."""
    rows = torch.arange(height, device=device)[:, None] % 2
    cols = torch.arange(width, device=device)[None, :] % 2
    red = (rows == 0) & (cols == 0)
    blue = (rows == 1) & (cols == 1)
    return torch.stack([red, ~(red | blue), blue]).float()[None]


def mosaic(x: torch.Tensor) -> torch.Tensor:
    """Keep each pixel's RGGB channel: ``(N, 3, H, W)`` to ``(N, 1, H, W)``."""
    return (x * bayer_masks(x.shape[2], x.shape[3], x.device).to(x)).sum(dim=1, keepdim=True)


_GREEN_KERNEL = [[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]]
_RED_BLUE_KERNEL = [[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]]

# Malvar, He & Cutler 2004, divided by 8 below.
_MHC_GREEN = [[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]]
_MHC_ROW = [[0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, 0.5, 0, 0]]
_MHC_DIAGONAL = [[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]]


def _shifted(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """``x[..., y + dy, x + dx]`` for ``|dy|, |dx| <= 2``, reflect-padded at the borders."""
    height, width = x.shape[-2:]
    padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
    return padded[..., 2 + dy : 2 + dy + height, 2 + dx : 2 + dx + width]


def _colour_difference_planes(bayer: torch.Tensor, green: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Red and blue as ``green`` plus the bilinearly interpolated colour differences."""
    spread = torch.tensor(_RED_BLUE_KERNEL, dtype=bayer.dtype, device=bayer.device)[None, None]
    planes = []
    for c in (0, 2):
        difference = (bayer - green) * masks[:, c : c + 1]
        planes.append(green + F.conv2d(F.pad(difference, (1, 1, 1, 1), mode="reflect"), spread))
    return torch.cat([planes[0], green, planes[1]], dim=1)


def _directional(bayer: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Hamilton-Adams green along rows and along columns, choosing per pixel like AHD."""
    is_green = masks[:, 1:2] > 0
    candidates = []
    for dy, dx in ((0, 1), (1, 0)):
        before, after = _shifted(bayer, -dy, -dx), _shifted(bayer, dy, dx)
        estimate = (before + after) / 2 + (2 * bayer - _shifted(bayer, -2 * dy, -2 * dx) - _shifted(bayer, 2 * dy, 2 * dx)) / 4
        # LibRaw's ULIM: the estimate stays between the two green neighbours.
        estimate = torch.maximum(torch.minimum(estimate, torch.maximum(before, after)), torch.minimum(before, after))
        rgb = _colour_difference_planes(bayer, torch.where(is_green, bayer, estimate), masks)
        variation = sum((rgb - _shifted(rgb, s * dy, s * dx)).abs().sum(dim=1, keepdim=True) for s in (-1, 1))
        candidates.append((rgb, F.avg_pool2d(F.pad(variation, (1, 1, 1, 1), mode="reflect"), 3, stride=1)))
    (along_rows, row_variation), (along_cols, col_variation) = candidates
    return torch.where(row_variation <= col_variation, along_rows, along_cols)


def demosaic(bayer: torch.Tensor, method: str = DEMOSAIC) -> torch.Tensor:
    """Demosaic an RGGB mosaic.

    How the channels' noise is correlated after demosaicing matters here:
    ``rgb_cam`` has large negative terms, in which correlated noise largely
    cancels and independent noise does not. LibRaw's AHD interpolates green
    along rows and along columns, red and blue as green plus the interpolated
    colour differences ``R - G`` and ``B - G``, and keeps, per pixel, the
    direction whose result is the more homogeneous.

    - ``"directional"``: that structure, with AHD's CIELab homogeneity replaced
      by the smaller local variation along the direction (3×3 mean). Closest
      to LOD: on train pairs (#52) it reproduces the camera-space correlations
      of the real noise (R-G, R-B, G-B about 0.75 / 0.33 / 0.57 against 0.77 /
      0.33 / 0.55) and blue's variance within 6%; red's LOD-domain variance
      reads about 1.4 times too high.
    - ``"chroma"``: green by Malvar-He-Cutler, red and blue from the colour
      differences, with no choice of direction; red and blue noise come out
      too correlated (0.62 against 0.33) and blue's too weak.
    - ``"mhc"``: Malvar, He & Cutler 2004, gradient-corrected linear kernels.
    - ``"bilinear"``: each channel on its own; its channels' noise is nearly
      independent, and LOD-domain noise comes out 1.5 to 2 times too high.

    Reflect padding keeps the pattern's parity at the borders, so border pixels
    see real samples of the right channels.

    Args:
        bayer: Shape ``(N, 1, H, W)``, ``H`` and ``W`` at least 3.
        method: ``"directional"``, ``"chroma"``, ``"mhc"`` or ``"bilinear"``.

    Returns:
        rgb: Shape ``(N, 3, H, W)``; measured samples are kept unchanged.

    Raises:
        ValueError: Unknown method.
    """
    _, _, height, width = bayer.shape
    masks = bayer_masks(height, width, bayer.device).to(bayer)
    if method == "bilinear":
        kernels = torch.tensor([_RED_BLUE_KERNEL, _GREEN_KERNEL, _RED_BLUE_KERNEL], dtype=bayer.dtype, device=bayer.device)
        return F.conv2d(F.pad(bayer * masks, (1, 1, 1, 1), mode="reflect"), kernels[:, None], groups=3)
    if method == "directional":
        return _directional(bayer, masks)
    if method == "chroma":
        green_kernel = torch.tensor(_MHC_GREEN, dtype=bayer.dtype, device=bayer.device)[None, None] / 8
        green_at_rb = F.conv2d(F.pad(bayer, (2, 2, 2, 2), mode="reflect"), green_kernel)
        return _colour_difference_planes(bayer, torch.where(masks[:, 1:2] > 0, bayer, green_at_rb), masks)
    if method != "mhc":
        raise ValueError(f"未知的去馬賽克方法：{method}")
    row = torch.tensor(_MHC_ROW, dtype=bayer.dtype, device=bayer.device)
    kernels = torch.stack([torch.tensor(_MHC_GREEN, dtype=bayer.dtype, device=bayer.device), row, row.T,
                           torch.tensor(_MHC_DIAGONAL, dtype=bayer.dtype, device=bayer.device)]) / 8
    green_at_rb, along_row, along_col, diagonal = F.conv2d(F.pad(bayer, (2, 2, 2, 2), mode="reflect"), kernels[:, None]).unbind(1)
    raw = bayer[:, 0]
    rows = torch.arange(height, device=bayer.device)[:, None] % 2
    cols = torch.arange(width, device=bayer.device)[None, :] % 2
    red_site = (rows == 0) & (cols == 0)
    blue_site = (rows == 1) & (cols == 1)
    green_red_row = (rows == 0) & (cols == 1)
    green_blue_row = (rows == 1) & (cols == 0)
    red = torch.where(red_site, raw, torch.where(green_red_row, along_row, torch.where(green_blue_row, along_col, diagonal)))
    blue = torch.where(blue_site, raw, torch.where(green_blue_row, along_row, torch.where(green_red_row, along_col, diagonal)))
    green = torch.where(red_site | blue_site, green_at_rb, raw)
    return torch.stack([red, green, blue], dim=1)


DEMOSAIC_ROWS = 1024
"""Rows demosaiced at a time by :func:`demosaic_in_strips`."""
DEMOSAIC_MARGIN = 16
"""Extra rows above and below each strip; more than :func:`demosaic`'s reach of 5 pixels."""


def demosaic_in_strips(
    bayer: torch.Tensor,
    convert: Callable[[torch.Tensor], torch.Tensor] | None = None,
    rows: int = DEMOSAIC_ROWS,
    margin: int = DEMOSAIC_MARGIN,
) -> torch.Tensor:
    """:func:`demosaic` a large mosaic strip by strip, to bound GPU memory.

    At the sensor's resolution the directional demosaic needs about 3 GB at
    once; in strips of 1024 rows, under 1 GB. Each strip is demosaiced with
    ``margin`` rows of real neighbours on both sides, which are then dropped,
    so the result equals demosaicing the whole mosaic. Strips start on even
    rows, keeping the RGGB phase.

    Args:
        bayer: Shape ``(N, 1, H, W)``.
        convert: Applied to each demosaiced strip, for example the colour
            matrix, so that its intermediates stay strip-sized too.
        rows: Rows per strip, even.
        margin: Extra rows, even.

    Returns:
        rgb: ``convert(demosaic(bayer))``, shape ``(N, C, H, W)``.

    Raises:
        ValueError: ``rows`` or ``margin`` is odd.
    """
    if rows % 2 or margin % 2:
        raise ValueError(f"rows 與 margin 必須是偶數：{rows}、{margin}")
    convert = convert or (lambda rgb: rgb)
    height = bayer.shape[2]
    parts = []
    for top in range(0, height, rows):
        low, high = max(top - margin, 0), min(top + rows + margin, height)
        strip = convert(demosaic(bayer[:, :, low:high]))
        parts.append(strip[:, :, top - low : top - low + min(rows, height - top)])
    return torch.cat(parts, dim=2)


def luminance_median(linear: torch.Tensor) -> torch.Tensor:
    """Median Rec. 709 luminance of each image, shape ``(N,)``."""
    weights = torch.tensor(LUMA_WEIGHTS, dtype=linear.dtype, device=linear.device).view(1, 3, 1, 1)
    return (linear * weights).sum(dim=1).flatten(1).median(dim=1).values


@dataclass(frozen=True)
class Conditions:
    """Shooting conditions of one LOD frame, borrowed by a synthetic image.

    Attributes:
        wb: White-balance gains ``(R, G, B)`` of the illuminant, ``G = 1``;
            the camera divides by them, so values above 1 mean less of that channel.
        brightness: Median Rec. 709 luminance of the LOD frame, linear.
        a: Noise slope in the Bayer domain, after the exposure ratio.
        b: Read-noise variance in the Bayer domain. :func:`measure_conditions`
            sets 0; :func:`add_bayer_noise` also takes negative values (a mean
            offset, as in :mod:`rmvaes.denoise`).
    """

    wb: tuple[float, float, float]
    brightness: float
    a: float
    b: float


def lod_color_matrix(wb: tuple[float, float, float] | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Linear sRGB to LOD linear RGB for a scene lit by an illuminant with gains ``wb``.

    ``rgb_cam @ diag(1 / wb) @ cam_rgb``: neutral surfaces come out green
    unless ``wb`` is all ones.

    Args:
        wb: ``(R, G, B)`` gains, or a tensor of shape ``(N, 3)``.

    Returns:
        matrix: ``3×3`` array, or ``(N, 3, 3)`` tensor for tensor input.
    """
    cam_rgb, rgb_cam = camera_matrices()
    if isinstance(wb, torch.Tensor):
        inv = torch.diag_embed(1.0 / wb.double())
        return (_matrix(rgb_cam, inv) @ inv @ _matrix(cam_rgb, inv)).float()
    return rgb_cam @ np.diag(1.0 / np.asarray(wb, dtype=np.float64)) @ cam_rgb


def add_bayer_noise(bayer: torch.Tensor, a: torch.Tensor, b: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Poisson-Gaussian noise with variance ``a * mean + b``, per image.

    Same model as :mod:`rmvaes.denoise`: ``a * Poisson(x / a)`` plus Gaussian
    noise of variance ``b`` when ``b > 0``, or plus the mean offset ``-b / a``
    when ``b < 0``.

    Args:
        bayer: Clean mosaic, shape ``(N, 1, H, W)``, non-negative.
        a: Shape ``(N,)``, positive.
        b: Shape ``(N,)``.
        generator: Random generator on ``bayer``'s device.

    Returns:
        noisy: Same shape; may be negative or above 1, clipping is left to the caller.
    """
    a = a.to(bayer).view(-1, 1, 1, 1)
    b = b.to(bayer).view(-1, 1, 1, 1)
    shot = a * torch.poisson(bayer.clamp_min(0) / a, generator=generator)
    read = torch.randn(bayer.shape, generator=generator, device=bayer.device, dtype=bayer.dtype)
    return shot + torch.sqrt(b.clamp_min(0)) * read + (-b).clamp_min(0) / a


def sensor_noise(
    clean: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    generator: torch.Generator | None = None,
    scale: float = LOD_DOWNSCALE,
) -> torch.Tensor:
    """Pass a clean LOD linear image through the sensor, LibRaw and LOD's resize again, with noise.

    LOD converted every frame at the sensor's full resolution and shrank it
    afterwards (:data:`rmvaes.config.LOD_DOWNSCALE`), so noise and clipping
    happen at ``scale`` times the output size: bilinear upsampling to that
    size, back to camera space, RGGB mosaic, Bayer noise, clip to ``[0, 1]``,
    demosaic (:func:`demosaic`, in strips), ``rgb_cam``, clip to ``[0, 1]`` (LibRaw's output is
    unsigned, so negative results of ``rgb_cam`` are lost there too), then
    bilinear downsampling without antialiasing, as ``cv2.INTER_LINEAR`` does.

    Args:
        clean: LOD linear RGB, shape ``(N, 3, H, W)``.
        a: Bayer-domain noise slope, shape ``(N,)``.
        b: Bayer-domain intercept, shape ``(N,)``.
        generator: Random generator on ``clean``'s device.
        scale: Sensor size over output size; ``1`` skips the resizing.

    Returns:
        noisy: LOD linear RGB, same shape, in ``[0, 1]``.
    """
    cam_rgb, rgb_cam = camera_matrices()
    height, width = clean.shape[2:]
    full = clean
    if scale != 1:
        size = (round(height * scale), round(width * scale))
        full = F.interpolate(clean, size=size, mode="bilinear", align_corners=False)
    bayer = mosaic(apply_matrix(full, _matrix(cam_rgb, full)).clamp_min(0.0))
    noisy = add_bayer_noise(bayer, a, b, generator).clamp(0.0, 1.0)
    out = demosaic_in_strips(noisy, lambda rgb: apply_matrix(rgb, _matrix(rgb_cam, rgb)).clamp(0.0, 1.0))
    if scale != 1:
        out = F.interpolate(out, size=(height, width), mode="bilinear", align_corners=False, antialias=False)
    return out


def unprocess(
    srgb: torch.Tensor,
    conditions: list[Conditions],
    tone_curve: bool = True,
    noise: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Turn white-balanced sRGB photos into linear images in LOD's ``RAW_dark`` space.

    Args:
        srgb: sRGB images, shape ``(N, 3, H, W)``, float in ``[0, 1]``.
        conditions: One :class:`Conditions` per image.
        tone_curve: Undo Brooks et al.'s smoothstep curve before the sRGB curve.
        noise: Add Bayer-domain noise; ``False`` returns the clean image.
        generator: Random generator on ``srgb``'s device, for reproducible noise.

    Returns:
        linear: LOD linear RGB, same shape, in ``[0, 1]``. Encode it with
        :func:`to_uint16` to get file values.

    Raises:
        ValueError: Shapes do not match.
    """
    if srgb.dim() != 4 or srgb.shape[1] != 3 or len(conditions) != srgb.shape[0]:
        raise ValueError(f"需要 (N, 3, H, W) 的影像與 N 組條件，收到 {tuple(srgb.shape)} 與 {len(conditions)} 組")
    x = srgb.float()
    if tone_curve:
        x = inverse_smoothstep(x)
    x = srgb_to_linear(x)

    wb = torch.tensor([c.wb for c in conditions], dtype=torch.float64, device=x.device)
    x = apply_matrix(x, lod_color_matrix(wb))
    target = torch.tensor([c.brightness for c in conditions], dtype=x.dtype, device=x.device)
    x = x * (target / luminance_median(x).clamp_min(1e-6)).view(-1, 1, 1, 1)
    if not noise:
        return x.clamp(0.0, 1.0)
    a = torch.tensor([c.a for c in conditions], dtype=x.dtype, device=x.device)
    b = torch.tensor([c.b for c in conditions], dtype=x.dtype, device=x.device)
    return sensor_noise(x, a, b, generator)


SATURATED = 0.98
"""Pixels with a channel at or above this are left out of the white-balance estimate."""
CALIBRATION_RADIUS = 8
"""Box radius that smooths the per-pixel correction of :func:`measure_conditions`."""


def _green_noise(linear: torch.Tensor) -> NoiseFit:
    """Noise fit of the green camera channel of one LOD linear image ``(1, 3, H, W)``."""
    cam_rgb, _ = camera_matrices()
    raw = apply_matrix(linear.double(), cam_rgb)
    return estimate_noise(raw[0, 1].cpu().numpy())


def measure_conditions(
    linear: np.ndarray, iterations: int = 3, seed: int = 0, device: torch.device | str = "cpu"
) -> Conditions | None:
    """Measure the shooting conditions of one LOD frame.

    Every reading of a noisy frame is biased: demosaicing lowers the measured
    noise, and LibRaw clips the negative results of ``rgb_cam`` at 0, which
    raises the noise reading, makes its intercept negative, and lifts the mean
    of weak channels by amounts that depend on the frame. So the frame is
    calibrated by simulation, until a simulated frame reads like the real one:

    1. Read the real frame: the noise line of its green camera channel, and its
       denoised version (:func:`rmvaes.denoise.denoise`).
    2. Start from the denoised frame as the clean stand-in and ``a`` as read.
       The sensor model is shot noise only (``b = 0``): LOD clips the Bayer
       data at 0 after subtracting the black level, and :func:`sensor_noise`
       does the same, which explains the negative intercepts and the mean
       offset of dark pixels. A dark frame's bins also span too narrow a range
       to separate a slope from an intercept.
    3. Pass the stand-in through :func:`sensor_noise` with ``a``, then read the
       result the same way, minus the reading of the stand-in itself (its
       residual noise and smoothing artefacts, about a fifth of the noise on
       dark frames). At the 25th and 75th percentiles of the real bin means,
       divide the real reading by that gain over ``a * level``, and fit the
       new ``a`` through those points and the origin.
       Then move the stand-in by the gap between the real and the simulated
       frame's denoised versions, box-blurred to keep their residual noise out.
       The gap is largest in dark pixels, where clipping lifts the mean most,
       so it is corrected pixel by pixel rather than by one offset. Repeat
       ``iterations`` times.

    White balance is then the grey-world estimate of the stand-in in camera
    space (``mean(G) / mean(channel)`` over pixels unsaturated in the real
    frame), and brightness its median luminance.

    Args:
        linear: Decoded ``RAW_dark`` frame, ``(H, W, 3)`` RGB.
        iterations: Calibration passes.
        seed: Seed of the simulated noise.
        device: Where to simulate; the sensor-resolution frames are large, a GPU is much faster.

    Returns:
        conditions: The frame's conditions, or ``None`` when a noise line has
        ``a <= 0`` or no pixel is unsaturated.
    """
    x = torch.from_numpy(np.ascontiguousarray(linear, dtype=np.float32)).permute(2, 0, 1)[None].to(device)
    unsaturated = torch.from_numpy(linear.max(axis=-1) < SATURATED).to(device)
    if not unsaturated.any():
        return None
    measured = _green_noise(x)
    if measured.a <= 0:
        return None
    a_lod, b_lod = noise_params([estimate_image_noise(linear.astype(np.float32))])
    a_lod, b_lod = a_lod.to(device), b_lod.to(device)
    clean = denoise(x, a_lod, b_lod)

    levels = np.percentile(measured.means[measured.kept], [25, 75])
    if levels[1] <= levels[0] or np.any(measured.variance(levels) <= 0):
        return None
    generator = torch.Generator(device=device).manual_seed(seed)
    proxy, a = clean, measured.a
    for _ in range(iterations):
        simulated = sensor_noise(proxy, torch.tensor([a], device=device), torch.tensor([0.0], device=device), generator)
        fit = _green_noise(simulated)
        if fit.a <= 0:
            return None
        floor = np.maximum(_green_noise(proxy).variance(levels), 0.0)
        gain = (fit.variance(levels) - floor) / (a * levels)
        if np.any(gain <= 0):
            return None
        corrected = measured.variance(levels) / gain
        a = float(np.sum(corrected * levels) / np.sum(levels * levels))
        gap = box_mean(clean - denoise(simulated, a_lod, b_lod), CALIBRATION_RADIUS)
        proxy = (proxy + gap).clamp(0.0, 1.0)

    cam_rgb, _ = camera_matrices()
    mean = apply_matrix(proxy.double(), cam_rgb)[0][:, unsaturated].mean(dim=1)
    if (mean <= 0).any():
        return None
    return Conditions(
        wb=(float(mean[1] / mean[0]), 1.0, float(mean[1] / mean[2])),
        brightness=float(luminance_median(proxy).item()),
        a=a,
        b=0.0,
    )


def to_uint16(linear: torch.Tensor) -> np.ndarray:
    """Encode linear LOD RGB like a ``RAW_dark`` file: BT.709 curve, 16-bit, HWC, RGB order.

    Args:
        linear: Shape ``(3, H, W)`` in ``[0, 1]``.

    Returns:
        image: ``uint16`` array of shape ``(H, W, 3)``.
    """
    encoded = encode_tensor(linear.float().clamp(0.0, 1.0))
    return (encoded * 65535 + 0.5).floor().clamp(0, 65535).to(torch.int32).permute(1, 2, 0).cpu().numpy().astype(np.uint16)

