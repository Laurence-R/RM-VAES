"""GPU tone-mapping operators used by the HDR preprocessing pipeline.

All public functions keep tensors on the same device as the input. Linear TM
follows OpenCV ``createTonemap`` (per-image min-max + gamma). Reinhard TM
follows OpenCV ``createTonemapReinhard`` but does not mutate the intensity
parameter between calls.
"""

from __future__ import annotations

import kornia as K
import torch


def _as_nchw(images: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Ensure the tensor has a batch dimension.

    Args:
        images: RGB tensor of shape (C, H, W) or (N, C, H, W).

    Returns:
        batch: Tensor of shape (N, C, H, W).
        squeezed: Whether a batch dimension was added and should be removed later.
    """
    if images.ndim == 3:
        return images.unsqueeze(0), True
    if images.ndim == 4:
        return images, False
    raise ValueError(f"Expected (C, H, W) or (N, C, H, W), got shape {tuple(images.shape)}")


def _minmax_normalize(images: torch.Tensor) -> torch.Tensor:
    """Independently stretch each image in a batch to [0, 1].

    Args:
        images: Float tensor of shape (N, C, H, W).

    Returns:
        normalized: Tensor of the same shape. Constant images are copied unchanged.
    """
    n = images.shape[0]
    flat = images.reshape(n, -1)
    min_v = flat.amin(dim=1).view(n, 1, 1, 1)
    max_v = flat.amax(dim=1).view(n, 1, 1, 1)
    span = max_v - min_v
    stretched = (images - min_v) / span.clamp(min=1e-8)
    return torch.where(span <= 1e-8, images, stretched)


def _apply_gamma(images: torch.Tensor, gamma: float) -> torch.Tensor:
    """Apply gamma correction if gamma is not 1.

    Args:
        images: Float tensor, typically already in [0, 1].
        gamma: Gamma value. ``1.0`` is a no-op.

    Returns:
        corrected: Tensor of the same shape.
    """
    if abs(gamma - 1.0) < 1e-8:
        return images
    return images.clamp(min=0.0).pow(1.0 / gamma)


def linear_tm_gpu(hdr: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Linear tone mapping on GPU: per-image min-max stretch, then gamma.

    Args:
        hdr: HDR RGB tensor on GPU, shape (C, H, W) or (N, C, H, W), float32.
        gamma: Gamma correction applied after normalization. Default 1.0.

    Returns:
        ldr: Tone-mapped RGB tensor on the same device and shape, float32 in [0, 1]
            (constant inputs are left unchanged, matching OpenCV).
    """
    batch, squeezed = _as_nchw(hdr)
    ldr = _apply_gamma(_minmax_normalize(batch), gamma)
    return ldr.squeeze(0) if squeezed else ldr


def reinhard_tm_gpu(
    hdr: torch.Tensor,
    gamma: float = 1.0,
    intensity: float = 0.0,
    light_adapt: float = 1.0,
    color_adapt: float = 0.0,
) -> torch.Tensor:
    """Photographic Reinhard tone mapping on GPU.

    The operator matches OpenCV ``createTonemapReinhard``:
    min-max linear TM, global Reinhard with light/color adaptation, then
    a second min-max linear TM with gamma.

    Args:
        hdr: HDR RGB tensor on GPU, shape (C, H, W) or (N, C, H, W), float32.
        gamma: Final gamma correction. Default 1.0.
        intensity: Brightness bias; OpenCV uses ``exp(-intensity)`` as the scale.
            Default 0.0.
        light_adapt: Mix between local and global luminance adaptation in [0, 1].
            Default 1.0 (fully local).
        color_adapt: Mix between per-channel and luminance adaptation in [0, 1].
            Default 0.0 (luminance only).

    Returns:
        ldr: Tone-mapped RGB tensor on the same device and shape, float32 in [0, 1].
    """
    batch, squeezed = _as_nchw(hdr)
    img = _minmax_normalize(batch)

    gray = K.color.rgb_to_grayscale(img)
    log_img = torch.log(gray.clamp(min=1e-4))

    n = img.shape[0]
    log_flat = log_img.reshape(n, -1)
    log_mean = log_flat.mean(dim=1).view(n, 1, 1, 1)
    log_min = log_flat.amin(dim=1).view(n, 1, 1, 1)
    log_max = log_flat.amax(dim=1).view(n, 1, 1, 1)

    key = (log_max - log_mean) / (log_max - log_min).clamp(min=1e-8)
    map_key = 0.3 + 0.7 * key.clamp(min=0.0).pow(1.4)
    intensity_scale = float(torch.exp(torch.tensor(-intensity)))

    chan_mean = img.mean(dim=(-2, -1), keepdim=True)
    gray_mean = gray.mean(dim=(-2, -1), keepdim=True)
    global_adapt = color_adapt * chan_mean + (1.0 - color_adapt) * gray_mean

    adapt = color_adapt * img + (1.0 - color_adapt) * gray
    adapt = light_adapt * adapt + (1.0 - light_adapt) * global_adapt
    adapt = (intensity_scale * adapt).clamp(min=0.0).pow(map_key)

    # 0 / (0 + 0) is NaN; OpenCV then spreads that through the final min-max stretch.
    denom = adapt + img
    img = torch.where(denom > 0, img / denom, torch.zeros_like(img))
    ldr = _apply_gamma(_minmax_normalize(img), gamma)
    ldr = torch.nan_to_num(ldr, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    return ldr.squeeze(0) if squeezed else ldr
