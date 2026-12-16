"""Learnable preprocessing of ROD Bayer planes in front of the detector (#121).

The whole chain of #110 as one module that the detector trains with
(``model.pre`` in ultralytics-hbd, #118)::

    PNG codes / 65535 (R, Gr, Gb, B) -> linear DN -> denoise (#108) -> half_rgb -> tone curve (#109) -> [0, 1] RGB
                                    \\-> parameter predictor -> lambda map, theta map -/

Without a predictor the denoiser's ``lambda`` and the tone curve's ``theta``
are learned global values ("fixed parameters"). With one, a small network
looks at the frame at 1/16 resolution and offsets them per cell; its last
layer starts at 0, so training starts from the global values. At the start
(``lambda = 1``, ``theta = 0``) the output is the #103 ``log`` input of the
denoised frame.

Everything runs in FP32 with autocast off, also in a model converted to FP16
(the validator does that under AMP); the output is cast back to the input's
dtype for the detector.

With ``scale`` below 1 the RGB is then shrunk for a smaller detector input
(#125): the noise is handled at full resolution, only the detector sees fewer
pixels. See :func:`fit_detector`.

In training the chain is checkpointed: at 1440 x 1440 its intermediates take
about 0.5 GiB per frame, which would not leave room for batch 8 on a 10 GB
GPU. The backward pass runs the forward once more instead (same values).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from rmvaes.config import DETECTOR_STRIDE, PREDICTOR_STRIDE, PREDICTOR_WIDTH, TONE_SEGMENTS
from rmvaes.detector_input import decode_sqrt
from rmvaes.raw_denoise import RawDenoiser
from rmvaes.tone_curve import ToneCurve, log_encode

BAYER_PLANES = 4
"""Input channels: R, Gr, Gb, B, the RGGB cell read row by row (``scripts/make_rod_detection_data.py --layout bayer``)."""


def half_rgb(planes: torch.Tensor) -> torch.Tensor:
    """R, mean of the two greens, B, from planes in R, Gr, Gb, B order.

    Args:
        planes: Shape ``(N, 4, H, W)``.

    Returns:
        rgb: Shape ``(N, 3, H, W)``.
    """
    return torch.stack([planes[:, 0], (planes[:, 1] + planes[:, 2]) / 2, planes[:, 3]], dim=1)


def detector_size(height: int, width: int, scale: float, stride: int = DETECTOR_STRIDE) -> tuple[int, int, int, int]:
    """Size of the image content and of the padded detector input after scaling.

    Args:
        height: Input height.
        width: Input width.
        scale: Factor in ``(0, 1]``.
        stride: The padded sides are multiples of it.

    Returns:
        sizes: ``(content_height, content_width, padded_height, padded_width)``.

    Raises:
        ValueError: ``scale`` is not in ``(0, 1]``.
    """
    if not 0 < scale <= 1:
        raise ValueError(f"縮放比例要在 (0, 1]，收到 {scale}")
    h, w = round(height * scale), round(width * scale)
    return h, w, -(-h // stride) * stride, -(-w // stride) * stride


def fit_detector(image: torch.Tensor, scale: float, stride: int = DETECTOR_STRIDE) -> torch.Tensor:
    """Shrink an image for the detector and pad it to a multiple of the stride.

    Bilinear with antialiasing (each output pixel averages the input it covers),
    then zeros on the right and bottom, so the content keeps its origin and
    box coordinates only change by the factor of each axis. With ``scale`` 1
    the image is returned as is.

    Args:
        image: Shape ``(N, C, H, W)``.
        scale: Factor in ``(0, 1]``.
        stride: The output sides are multiples of it (when ``scale`` < 1).

    Returns:
        image: Shape ``(N, C, padded_height, padded_width)`` from :func:`detector_size`.
    """
    if scale == 1:
        return image
    h, w, ph, pw = detector_size(image.shape[-2], image.shape[-1], scale, stride)
    out = F.interpolate(image, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
    return F.pad(out, (0, pw - w, 0, ph - h))


class DetectorResize(nn.Module):
    """:func:`fit_detector` as a module, for detectors fed a fixed transform (the ``linear`` and ``log`` baselines).

    Args:
        scale: Factor in ``(0, 1]``.
        channels: Input and output channels.
    """

    def __init__(self, scale: float, channels: int = 3) -> None:
        super().__init__()
        detector_size(1, 1, scale)
        self.scale = scale
        self.in_channels = self.out_channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Resize.

        Args:
            x: Shape ``(N, C, H, W)``.

        Returns:
            image: See :func:`fit_detector`.
        """
        return fit_detector(x, self.scale)


class ParamPredictor(nn.Module):
    """Small CNN from log-encoded planes to low-resolution parameter maps.

    The planes are averaged over ``stride`` x ``stride`` cells, then go through
    three 3 x 3 convolutions with ReLU; a 1 x 1 convolution reads each cell's
    features together with their image-wide mean (day or night, overall
    brightness). The 1 x 1 layer starts at 0, so every map starts at 0.

    Args:
        in_channels: Input planes.
        out_channels: Maps: 1 log-``lambda`` offset and the tone curve's ``theta`` offsets.
        width: Feature channels.
        stride: Input pixels per cell.
    """

    def __init__(self, in_channels: int = BAYER_PLANES, out_channels: int = 1 + TONE_SEGMENTS,
                 width: int = PREDICTOR_WIDTH, stride: int = PREDICTOR_STRIDE) -> None:
        super().__init__()
        self.stride = stride
        self.body = nn.ModuleList([
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.Conv2d(width, width, 3, padding=1),
            nn.Conv2d(width, width, 3, padding=1),
        ])
        self.head = nn.Conv2d(2 * width, out_channels, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Predict the maps.

        Args:
            u: Log-encoded planes in ``[0, 1]``, shape ``(N, in_channels, H, W)``.

        Returns:
            maps: Shape ``(N, out_channels, ceil(H / stride), ceil(W / stride))``, in ``u``'s dtype.
        """
        dtype = u.dtype
        x = F.avg_pool2d(u, self.stride, ceil_mode=True)
        for conv in self.body:
            x = F.relu(F.conv2d(x, conv.weight.to(dtype), conv.bias.to(dtype), padding=1))
        x = torch.cat([x, x.mean(dim=(2, 3), keepdim=True).expand_as(x)], dim=1)
        return F.conv2d(x, self.head.weight.to(dtype), self.head.bias.to(dtype))


class RodPreprocessor(nn.Module):
    """Square-root PNG codes of the Bayer planes to the detector's ``[0, 1]`` RGB input.

    Args:
        predict: Add a :class:`ParamPredictor`; otherwise only the global parameters are learned.
        checkpointed: Recompute the chain in the backward pass instead of keeping its
            intermediates (only in training mode with gradients on).
        scale: Shrink the output by this factor for the detector (:func:`fit_detector`); 1 keeps it.
    """

    in_channels = BAYER_PLANES
    out_channels = 3

    def __init__(self, predict: bool = False, checkpointed: bool = True, scale: float = 1.0) -> None:
        super().__init__()
        detector_size(1, 1, scale)
        self.checkpointed = checkpointed
        self.scale = scale
        self.denoise = RawDenoiser()
        self.tone = ToneCurve()
        self.predictor = ParamPredictor(out_channels=1 + self.tone.segments) if predict else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preprocess a batch.

        Args:
            x: PNG codes divided by 65535, shape ``(N, 4, H, W)``, planes R, Gr, Gb, B.

        Returns:
            image: Shape ``(N, 3, H, W)``, or the padded size of :func:`detector_size` when
            ``scale`` < 1, in ``[0, 1]``, in ``x``'s dtype.

        Raises:
            ValueError: ``x`` does not have 4 channels.
        """
        if x.dim() != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"輸入要是 (N, {self.in_channels}, H, W) 的 Bayer 平面，收到 {tuple(x.shape)}")
        if self.checkpointed and self.training and torch.is_grad_enabled():
            image = checkpoint(self._chain, x, use_reentrant=False)
        else:
            image = self._chain(x)
        return fit_detector(image, self.scale).to(x.dtype)

    def _chain(self, x: torch.Tensor) -> torch.Tensor:
        """Decode, denoise, ``half_rgb`` and tone-map in FP32 with autocast off.

        Args:
            x: PNG codes divided by 65535, shape ``(N, 4, H, W)``.

        Returns:
            image: Shape ``(N, 3, H, W)``, in ``[0, 1]``, FP32 or wider.
        """
        with torch.autocast(x.device.type, enabled=False):
            dn = decode_sqrt(x)
            log_map = theta_map = None
            if self.predictor is not None:
                maps = self.predictor(log_encode(dn))
                log_map, theta_map = maps[:, :1], maps[:, 1:]
            return self.tone(half_rgb(self.denoise(dn, log_map)), theta_map)
