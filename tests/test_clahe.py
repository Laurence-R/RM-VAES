"""High-bit-depth CLAHE on linear images."""

import numpy as np
import pytest
import torch

from rmvaes.clahe import clahe_hbd, luminance
from rmvaes.encoding import decode_tensor, encode_tensor
from rmvaes.enhance import apply_clahe_gpu

AXES = ("bt709", "log2")


def _gray(lum: torch.Tensor) -> torch.Tensor:
    """Grey linear RGB whose luminance is ``lum`` (shape ``(N, 1, H, W)``)."""
    return lum.expand(-1, 3, -1, -1).clone()


def _scene(height=240, width=320, seed=0) -> torch.Tensor:
    """Smooth log-luminance field spanning about 10 stops, with mild colour."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    stops = -11 + 4 * yy + 3 * torch.sin(6 * xx) * torch.cos(4 * yy) + 0.3 * torch.rand(height, width, generator=g)
    lum = torch.exp2(stops)[None, None]
    tint = torch.tensor([0.8, 1.0, 1.2]).view(1, 3, 1, 1)
    return (lum * tint).clamp(0, 1)


def _position(x: torch.Tensor, axis: str = "bt709") -> torch.Tensor:
    """Luminance as a share of the histogram axis, from 0 to 1."""
    if axis == "log2":
        return (torch.log2(luminance(x).clamp_min(2**-16)) + 16) / 16
    return encode_tensor(luminance(x))


def _from_position(share: torch.Tensor, axis: str) -> torch.Tensor:
    """Linear luminance at a share of the histogram axis."""
    return torch.exp2(-16 + 16 * share) if axis == "log2" else decode_tensor(share)


@pytest.mark.parametrize("axis", AXES)
def test_constant_image_stays_constant(axis):
    out = clahe_hbd(torch.full((1, 3, 64, 96), 0.01), grid=(4, 4), axis=axis)
    assert torch.isfinite(out).all()
    assert out.std() < 1e-6 and 0 <= out.min() and out.max() <= 1


@pytest.mark.parametrize("axis", AXES)
def test_mapping_is_monotonic_in_luminance(axis):
    x = _scene()
    out = clahe_hbd(x, grid=(1, 1), axis=axis)
    order = torch.argsort(luminance(x).flatten())
    sorted_out = luminance(out).flatten()[order]
    # Non-decreasing up to float32 rounding.
    assert (torch.diff(sorted_out) >= -1e-6 * sorted_out[1:]).all()


def test_output_is_continuous_not_256_levels():
    x = _scene()
    out = clahe_hbd(x, grid=(4, 4))
    assert luminance(out).unique().numel() > 20_000
    # Kornia's CLAHE, the old operator, has at most 256 output levels of Y.
    old = apply_clahe_gpu(x, grid_size=(4, 4))
    assert (old * 255).round().unique().numel() <= 256


@pytest.mark.parametrize("axis", AXES)
def test_tiny_clip_limit_returns_the_input(axis):
    x = _scene()
    for grid in ((1, 1), (4, 4)):
        out = clahe_hbd(x, clip_limit=1e-6, grid=grid, axis=axis)
        assert torch.allclose(out, x, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("axis", AXES)
def test_without_clipping_the_axis_becomes_uniform(axis):
    g = torch.Generator().manual_seed(1)
    share_in = (0.3 + 0.12 * torch.randn(1, 1, 300, 400, generator=g)).clamp(0.01, 0.99)
    out = clahe_hbd(_gray(_from_position(share_in, axis)), clip_limit=0, grid=(1, 1), axis=axis)
    share = _position(out, axis).flatten()
    q = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    assert torch.quantile(share, q) == pytest.approx(q, abs=0.01)


@pytest.mark.parametrize("axis", AXES)
def test_dark_input_keeps_its_contrast(axis):
    dark = _scene() * 2**-6  # about 16 stops below 1 at the darkest
    out = clahe_hbd(dark, grid=(4, 4), axis=axis)
    assert luminance(out).unique().numel() > 20_000
    assert _position(out, axis).std() > 0.5 * _position(dark, axis).std()
    # The old operator collapses the same input to a handful of levels.
    assert (apply_clahe_gpu(dark, grid_size=(4, 4)) * 255).round().unique().numel() < 20


def test_tile_borders_do_not_jump():
    x = _scene(seed=2)
    out = _position(clahe_hbd(x, grid=(4, 4)))[0, 0]
    inp = _position(x)[0, 0]
    # Neighbouring pixels differ about as much as the input allows times the clip limit.
    step_out = max(out.diff(dim=0).abs().max(), out.diff(dim=1).abs().max())
    step_in = max(inp.diff(dim=0).abs().max(), inp.diff(dim=1).abs().max())
    assert step_out < 4 * step_in


def test_chromaticity_is_kept():
    x = _scene()
    out = clahe_hbd(x, grid=(4, 4))
    unclipped = (out < 0.999).all(dim=1)
    ratio_in = (x[:, 0] / x[:, 2])[unclipped]
    ratio_out = (out[:, 0] / out[:, 2])[unclipped]
    assert torch.allclose(ratio_in, ratio_out, rtol=1e-4)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        clahe_hbd(torch.zeros(1, 1, 8, 8))
    with pytest.raises(ValueError):
        clahe_hbd(torch.zeros(1, 3, 8, 8), log2_min=0.0)
    with pytest.raises(ValueError):
        clahe_hbd(torch.zeros(1, 3, 8, 8), axis="srgb")


def test_bt709_axis_lifts_a_dark_image_and_log2_does_not():
    """Why ``bt709`` is the default.

    A linear night image has most pixels within a few stops and a long, sparse
    tail of dark noise. Equalizing log luminance gives the tail's many stops
    their share and pushes the median down.
    """
    g = torch.Generator().manual_seed(3)
    stops = -4 + 0.7 * torch.randn(1, 1, 300, 400, generator=g)
    tail = torch.rand(1, 1, 300, 400, generator=g) < 0.2
    stops[tail] = -14 + 8 * torch.rand(int(tail.sum()), generator=g)
    x = _gray(torch.exp2(stops))
    lifted = luminance(clahe_hbd(x, grid=(1, 1), axis="bt709")).median()
    lowered = luminance(clahe_hbd(x, grid=(1, 1), axis="log2")).median()
    assert lifted > luminance(x).median() > lowered


@pytest.mark.gpu
def test_cpu_and_gpu_agree():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    x = torch.cat([_scene(seed=s) for s in range(2)])
    cpu = clahe_hbd(x)
    gpu = clahe_hbd(x.cuda()).cpu()
    assert np.abs((gpu - cpu).numpy()).max() < 1e-4
