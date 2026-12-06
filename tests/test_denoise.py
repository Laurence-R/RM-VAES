"""Denoising: GAT, guided filter, exact unbiased inverse GAT."""

import numpy as np
import pytest
import torch

from rmvaes.denoise import (
    D_FLOOR,
    box_mean,
    denoise,
    denoise_image,
    gat,
    gat_inverse,
    guided_filter,
    noise_params,
    reliable,
)
from rmvaes.noise import NoiseFit


def _params(a: float, b: float) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor([[a]]), torch.tensor([[b]])


def _poisson_gaussian(lam: float, a: float, mu: float, s: float, n: int, seed: int = 0) -> torch.Tensor:
    """Samples of ``a * Poisson(lam) + N(mu, s**2)``, shape ``(1, 1, 1, n)``."""
    g = torch.Generator().manual_seed(seed)
    counts = torch.poisson(torch.full((n,), float(lam)), generator=g)
    return (a * counts + mu + s * torch.randn(n, generator=g)).view(1, 1, 1, n)


def _scene(height=120, width=160) -> torch.Tensor:
    """Piecewise smooth linear RGB with a sharp edge, values from 0.002 to 0.08."""
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    base = 0.002 + 0.03 * (1 + torch.sin(5 * xx) * torch.cos(3 * yy)) / 2
    base = base + 0.05 * (xx > 0.5)
    tint = torch.tensor([0.7, 1.0, 0.8]).view(1, 3, 1, 1)
    return base[None, None] * tint


def _add_noise(clean: torch.Tensor, a: float, mu: float = 0.0, seed: int = 0) -> torch.Tensor:
    """Poisson noise of gain ``a`` around ``clean``, shifted by ``mu``: variance ``a * mean - a * mu``."""
    g = torch.Generator().manual_seed(seed)
    return a * torch.poisson(clean / a, generator=g) + mu


def test_floor_is_the_minimum_of_the_closed_form():
    assert D_FLOOR == pytest.approx(0.8380823155304356, abs=1e-9)
    d = torch.linspace(0.5, 3.0, 2001, dtype=torch.float64)
    zero = torch.zeros(1, 1)
    g = gat_inverse(d.view(1, 1, 1, -1), zero + 1, zero, unbiased=True).flatten()
    # Below the floor the output is held, above it the curve rises.
    assert torch.all(torch.diff(g[d >= D_FLOOR]) >= 0)
    assert torch.all(g[d <= D_FLOOR] == g[d <= D_FLOOR][0])


@pytest.mark.parametrize(("a", "b"), [(0.002, 1e-6), (0.002, -2e-5), (0.0, 4e-6)])
def test_algebraic_inverse_undoes_the_transformation(a, b):
    x = torch.linspace(0.01, 1.0, 500).view(1, 1, 1, -1)
    pa, pb = _params(a, b)
    back = gat_inverse(gat(x, pa, pb), pa, pb, unbiased=False)
    assert torch.allclose(back, x, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize(("mu", "s"), [(0.0, 0.0), (0.0, 0.004), (0.01, 0.0), (0.01, 0.003)])
@pytest.mark.parametrize("lam", [5.0, 20.0, 200.0])
def test_transformed_noise_has_unit_variance(lam, mu, s):
    a = 0.002
    b = s**2 - a * mu
    z = _poisson_gaussian(lam, a, mu, s, 200_000)
    v = gat(z, *_params(a, b))
    assert v.var().item() == pytest.approx(1.0, abs=0.08)


def test_gaussian_channel_is_scaled_to_unit_variance():
    z = 0.05 + 0.003 * torch.randn(1, 1, 1, 200_000, generator=torch.Generator().manual_seed(0))
    v = gat(z, *_params(0.0, 0.003**2))
    assert v.var().item() == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("lam", [0.5, 2.0, 10.0, 100.0])
def test_unbiased_inverse_recovers_the_mean(lam):
    a, mu = 0.002, 0.01
    pa, pb = _params(a, -a * mu)
    z = _poisson_gaussian(lam, a, mu, 0.0, 400_000)
    expected = gat(z, pa, pb).mean().view(1, 1, 1, 1)
    true_mean = a * lam + mu
    unbiased = gat_inverse(expected, pa, pb).item()
    algebraic = gat_inverse(expected, pa, pb, unbiased=False).item()
    assert unbiased == pytest.approx(true_mean, abs=0.02 * a * lam + 1e-3 * a)
    # The algebraic inverse of an averaged value is low (by about a / 4 once lam > 2).
    assert true_mean - algebraic > 0.1 * a


def _guided_reference(guide: np.ndarray, x: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Direct, loop-based guided filter for one image, ``guide`` (H, W), ``x`` (C, H, W)."""

    def mean(img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        out = np.empty_like(img)
        for i in range(h):
            for j in range(w):
                out[i, j] = img[max(0, i - radius) : i + radius + 1, max(0, j - radius) : j + radius + 1].mean()
        return out

    result = []
    mean_g = mean(guide)
    var_g = mean(guide * guide) - mean_g**2
    for channel in x:
        mean_x = mean(channel)
        slope = (mean(guide * channel) - mean_g * mean_x) / (var_g + eps)
        offset = mean_x - slope * mean_g
        result.append(mean(slope) * guide + mean(offset))
    return np.stack(result)


def test_guided_filter_matches_reference():
    g = torch.Generator().manual_seed(0)
    guide = torch.rand(1, 1, 17, 23, generator=g, dtype=torch.float64)
    x = guide + 0.3 * torch.rand(1, 3, 17, 23, generator=g, dtype=torch.float64)
    out = guided_filter(guide, x, radius=3, eps=0.01)
    ref = _guided_reference(guide[0, 0].numpy(), x[0].numpy(), 3, 0.01)
    assert np.allclose(out[0].numpy(), ref, atol=1e-12)


def test_guided_filter_limits():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(1, 1, 20, 30, generator=g, dtype=torch.float64)
    # Large eps: a box filter applied twice.
    assert torch.allclose(guided_filter(x, x, 2, 1e9), box_mean(box_mean(x, 2), 2), atol=1e-6)
    # Tiny eps with the input as its own guide: the input.
    assert torch.allclose(guided_filter(x, x, 2, 1e-12), x, atol=1e-5)


def test_denoise_lowers_the_error_and_keeps_the_mean():
    a, mu = 0.0005, 0.004
    clean = _scene() + mu  # the noisy image's expected value
    noisy = _add_noise(clean - mu, a, mu)
    out = denoise(noisy, torch.full((1, 3), a), torch.full((1, 3), -a * mu))
    mse_in = ((noisy - clean) ** 2).mean()
    mse_out = ((out - clean) ** 2).mean()
    assert mse_out < 0.25 * mse_in
    # Unbiased: the mean of a dark flat region is kept within 3%.
    dark = (slice(None), slice(None), slice(20, 100), slice(10, 60))
    assert out[dark].mean().item() == pytest.approx(clean[dark].mean().item(), rel=0.03)


def test_denoise_keeps_the_edge():
    a = 0.0005
    clean = _scene()
    out = denoise(_add_noise(clean, a), torch.full((1, 3), a), torch.zeros(1, 3))
    # The step at x = 0.5 is 0.05 * tint; it should stay mostly within 3 pixels.
    col = clean.shape[-1] // 2
    left = out[..., col - 4].mean(dim=-1)
    right = out[..., col + 3].mean(dim=-1)
    step = torch.tensor([0.7, 1.0, 0.8]) * 0.05
    assert torch.all((right - left).flatten() > 0.8 * step)


def test_denoise_gaussian_fallback():
    clean = _scene()
    g = torch.Generator().manual_seed(2)
    noisy = clean + 0.004 * torch.randn(clean.shape, generator=g)
    out = denoise(noisy, torch.zeros(1, 3), torch.full((1, 3), 0.004**2))
    assert ((out - clean) ** 2).mean() < 0.25 * ((noisy.clamp(0, 1) - clean) ** 2).mean()


def test_denoise_handles_a_batch_with_different_noise():
    clean = _scene().repeat(2, 1, 1, 1)
    a = torch.tensor([[0.0005] * 3, [0.002] * 3])
    b = torch.zeros(2, 3)
    noisy = torch.cat([_add_noise(clean[:1], 0.0005), _add_noise(clean[1:], 0.002, seed=1)])
    out = denoise(noisy, a, b)
    single = torch.cat([denoise(noisy[i : i + 1], a[i : i + 1], b[i : i + 1]) for i in range(2)])
    assert torch.allclose(out, single)


def test_denoise_rejects_bad_shapes():
    with pytest.raises(ValueError):
        denoise(torch.zeros(1, 3, 8, 8), torch.ones(1, 1), torch.zeros(1, 3))
    with pytest.raises(ValueError):
        denoise(torch.zeros(3, 8, 8), torch.ones(1, 3), torch.zeros(1, 3))


def _fit(a: float, b: float, variances=(1e-5, 2e-5, 3e-5)) -> NoiseFit:
    v = np.asarray(variances)
    return NoiseFit(a, b, 0.9, 0.05, np.ones_like(v), v, np.ones_like(v), np.array([True, True, False]))


def test_noise_params_falls_back_to_gaussian():
    a, b = noise_params([[_fit(0.002, -1e-5), _fit(-0.001, 4e-5), _fit(0.0, 1e-6)]])
    assert a.shape == b.shape == (1, 3)
    assert a[0].tolist() == pytest.approx([0.002, 0.0, 0.0])
    # The fallback is the median of the kept bins (the first two).
    assert b[0].tolist() == pytest.approx([-1e-5, 1.5e-5, 1.5e-5])


@pytest.mark.gpu
def test_cpu_and_gpu_agree():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    clean = _scene().repeat(2, 1, 1, 1)
    noisy = _add_noise(clean, 0.001, 0.004)
    a, b = torch.full((2, 3), 0.001), torch.full((2, 3), -4e-6)
    cpu = denoise(noisy, a, b)
    gpu = denoise(noisy.cuda(), a.cuda(), b.cuda()).cpu()
    assert (gpu - cpu).abs().max().item() < 1e-5


def test_denoise_image_estimates_the_noise_and_reduces_it():
    rng = np.random.default_rng(0)
    yy, xx = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, 1, 400), indexing="ij")
    clean = np.stack([0.05 + 0.2 * xx, 0.1 + 0.3 * yy, 0.05 + 0.2 * xx * yy], axis=-1)
    noisy = np.clip(clean + np.sqrt(0.002 * clean) * rng.standard_normal(clean.shape), 0, 1)
    out = denoise_image(noisy)
    assert out.shape == (1, 3, 300, 400) and out.dtype == torch.float32
    restored = out[0].permute(1, 2, 0).double().numpy()
    assert np.abs(restored - clean).mean() < 0.5 * np.abs(noisy - clean).mean()
    with pytest.raises(ValueError):
        denoise_image(noisy[:20, :20])


def _graded_fit(a: float, b: float, error: float) -> NoiseFit:
    one = np.ones(3)
    return NoiseFit(a=a, b=b, r2=1.0, error=error, means=one, variances=one * 1e-4, counts=one, kept=one > 0)


def test_unreliable_channel_borrows_from_the_reliable_ones():
    fits = [[_graded_fit(5e-8, 4e-8, 0.44), _graded_fit(0.003, -1e-5, 0.04), _graded_fit(0.004, -2e-5, 0.07)]]
    a, b = noise_params(fits)
    assert a[0].tolist() == pytest.approx([0.0035, 0.003, 0.004])
    assert b[0].tolist() == pytest.approx([-1.5e-5, -1e-5, -2e-5])
    assert not reliable(_graded_fit(0.01, 0.0, float("inf"))) and reliable(_graded_fit(0.01, 0.0, 0.2))
    # Without any reliable channel the fits are kept; the pipeline skips such an image.
    a, _ = noise_params([[_graded_fit(5e-8, 4e-8, 0.5)] * 3])
    assert a[0, 0].item() == pytest.approx(5e-8)


def test_denoise_stays_finite_when_a_channel_reads_almost_no_noise():
    """A collapsed fit scales its channel by thousands; the guided filter must not cancel to NaN (#43)."""
    g = torch.Generator().manual_seed(5)
    x = (torch.rand(1, 3, 64, 64, generator=g) ** 4).clamp(0, 1)
    x[:, 0, :, :20] = 0.0
    x[:, 0, :, -20:] = 1.0
    out = denoise(x, torch.tensor([[5e-8, 0.003, 0.004]]), torch.tensor([[4e-8, -1e-5, -1e-5]]))
    assert torch.isfinite(out).all()
