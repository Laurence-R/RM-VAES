"""Learnable denoising of Bayer planes: guided filter with eps = lambda * window mean (#108)."""

import math

import pytest
import torch

from rmvaes.raw_denoise import RawDenoiser, box_mean, relative_guided_filter


def guided_filter(guide: torch.Tensor, x: torch.Tensor, radius: int, eps: float) -> torch.Tensor:
    """Reference: He et al.'s guided filter with a one-channel guide and a fixed ``eps``."""
    mean_g = box_mean(guide, radius)
    mean_x = box_mean(x, radius)
    var_g = (box_mean(guide * guide, radius) - mean_g**2).clamp_min(0)
    cov = box_mean(guide * x, radius) - mean_g * mean_x
    slope = cov / (var_g + eps)
    offset = mean_x - slope * mean_g
    return box_mean(slope, radius) * guide + box_mean(offset, radius)


def _noisy(level: float, shape=(1, 4, 48, 64), seed: int = 0) -> torch.Tensor:
    """Flat planes at ``level`` DN with shot-like noise of variance ``level``."""
    g = torch.Generator().manual_seed(seed)
    return level + math.sqrt(level) * torch.randn(shape, generator=g)


def test_matches_fixed_eps_filter_when_window_means_are_equal():
    # Columns repeat every 5 pixels with zero-mean texture, so every full 5 x 5
    # window has the same guide mean and eps = lam * mean is one number.
    pattern = torch.tensor([3.0, -1.0, 0.0, -4.0, 2.0])
    cols = pattern.repeat(8)
    scale = torch.tensor([1.0, 0.5, 0.7, 1.3]).view(1, 4, 1, 1)
    planes = 200.0 + 10.0 * scale * cols.view(1, 1, 1, -1).expand(1, 4, 20, 40)
    lam = 2.5
    got = relative_guided_filter(planes, lam, radius=2)
    guide = planes.mean(dim=1, keepdim=True)
    want = guided_filter(guide, planes, radius=2, eps=lam * 200.0)
    # Window means are equal only where the window and its neighbours lie inside.
    assert torch.allclose(got[..., 4:-4], want[..., 4:-4], rtol=1e-6)


@pytest.mark.parametrize("level", [0.0, 3.0, 1_000.0, 15_000_000.0])
def test_flat_planes_unchanged(level):
    planes = torch.full((1, 4, 16, 24), level)
    out = relative_guided_filter(planes, 1.0)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, planes, rtol=1e-6, atol=1e-6)


def test_mean_is_kept():
    planes = _noisy(500.0)
    out = relative_guided_filter(planes, 1.0)
    assert abs(out.mean().item() - planes.mean().item()) / planes.mean().item() < 1e-3


def test_larger_lambda_smooths_more():
    planes = _noisy(1_000.0)
    stds = [relative_guided_filter(planes, lam).std().item() for lam in (0.1, 1.0, 10.0)]
    assert stds[0] < planes.std().item()
    assert stds[0] > stds[1] > stds[2]


def test_shot_noise_is_removed_in_the_same_proportion_at_every_brightness():
    # Variance proportional to the signal: 4x brighter has 2x the noise. With
    # eps growing with the mean, the same lambda leaves the same fraction.
    g = torch.Generator().manual_seed(1)
    z = torch.randn((1, 4, 64, 64), generator=g)
    dark, bright = 100.0 + 10.0 * z, 400.0 + 20.0 * z
    left_dark = (relative_guided_filter(dark, 1.0) - 100.0).std() / 10.0
    left_bright = (relative_guided_filter(bright, 1.0) - 400.0).std() / 20.0
    assert left_dark < 0.8
    assert abs(left_bright / left_dark - 1) < 0.03


def test_edges_are_kept():
    planes = _noisy(100.0, shape=(1, 4, 32, 64))
    planes[..., 32:] += 9_900.0
    out = relative_guided_filter(planes, 1.0)
    left, right = out[..., 31].mean().item(), out[..., 32].mean().item()
    assert right - left > 0.95 * 9_900.0


def test_module_without_map_uses_the_global_lambda():
    planes = _noisy(300.0)
    model = RawDenoiser(init_lambda=2.0)
    assert torch.allclose(model(planes), relative_guided_filter(planes, 2.0), rtol=1e-6)
    zeros = torch.zeros(1, 1, 3, 4)
    assert torch.allclose(model(planes, zeros), model(planes), rtol=1e-6)


def test_lambda_map_is_upsampled_and_offsets_the_global_value():
    model = RawDenoiser(init_lambda=2.0)
    log_map = torch.tensor([[[[0.0, math.log(3.0)]]]])
    lam = model.lambda_map((4, 8), log_map)
    assert lam.shape == (1, 1, 4, 8)
    assert lam[..., 0].allclose(torch.tensor(2.0))
    assert lam[..., -1].allclose(torch.tensor(6.0))


def test_bad_shapes_are_rejected():
    model = RawDenoiser()
    with pytest.raises(ValueError):
        model(torch.zeros(4, 8, 8))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 4, 8, 8), torch.zeros(1, 2, 2, 2))
    with pytest.raises(ValueError):
        model(torch.zeros(2, 4, 8, 8), torch.zeros(1, 1, 2, 2))
    with pytest.raises(ValueError):
        RawDenoiser(init_lambda=0.0)


def test_gradients():
    g = torch.Generator().manual_seed(2)
    planes = (50 + 450 * torch.rand((1, 4, 7, 9), generator=g)).double().requires_grad_()
    log_lambda = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    log_map = (0.5 * torch.randn((1, 1, 2, 3), generator=g)).double().requires_grad_()

    def run(planes, log_lambda, log_map):
        up = torch.nn.functional.interpolate(log_map, size=(7, 9), mode="bilinear", align_corners=False)
        return relative_guided_filter(planes, (log_lambda + up).exp(), radius=1)

    assert torch.autograd.gradcheck(run, (planes, log_lambda, log_map))


def test_module_parameter_gets_a_gradient():
    model = RawDenoiser()
    model(_noisy(200.0)).square().mean().backward()
    assert model.log_lambda.grad is not None and model.log_lambda.grad.abs() > 0


def test_box_mean_window_matches_radius():
    # The filter relies on box_mean averaging a (2r + 1)-square window.
    x = torch.zeros(1, 1, 9, 9)
    x[..., 4, 4] = 25.0
    assert box_mean(x, 2)[..., 4, 4].item() == pytest.approx(1.0)


@pytest.mark.gpu
def test_cpu_and_gpu_agree():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    planes = _noisy(2_000.0, shape=(2, 4, 64, 96))
    log_map = 0.3 * torch.randn(2, 1, 4, 6)
    model = RawDenoiser()
    cpu = model(planes, log_map)
    gpu = model.cuda()(planes.cuda(), log_map.cuda()).cpu()
    assert torch.allclose(gpu, cpu, rtol=1e-5, atol=1e-2)
