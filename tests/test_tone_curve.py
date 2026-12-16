"""Learnable tone curve: fixed log, then a monotone piecewise-linear curve (#109)."""

import math

import numpy as np
import pytest
import torch

from rmvaes.detector_input import CODE_MAX, FULL_SCALE, LOG_KNEE, decode_sqrt, detector_input, encode_sqrt
from rmvaes.tone_curve import ToneCurve, apply_curve, curve_knots, log_encode

K = 8


def _sweep(n: int = 2_000) -> torch.Tensor:
    """DN from 0 to the full scale, dense in the dark, shape ``(1, 1, 1, n)``."""
    return torch.cat([torch.zeros(1), torch.logspace(-1, math.log10(FULL_SCALE), n - 1)]).view(1, 1, 1, n)


def test_zero_theta_is_the_log_baseline():
    rng = np.random.default_rng(0)
    dn = (rng.random((1, 3, 8, 12)) ** 4 * FULL_SCALE).astype(np.float32)
    scaled = torch.from_numpy(encode_sqrt(dn).astype(np.float32) / CODE_MAX)
    baseline = detector_input(scaled, "log")
    ours = ToneCurve()(decode_sqrt(scaled))
    assert torch.allclose(ours, baseline, atol=1e-6)


def test_log_encode_ends():
    dn = torch.tensor([-5.0, 0.0, LOG_KNEE, FULL_SCALE, 2 * FULL_SCALE])
    u = log_encode(dn)
    assert u[0] == 0 and u[1] == 0 and u[-1] == 1
    assert u[2].item() == pytest.approx(math.log(2) / math.log1p(FULL_SCALE / LOG_KNEE))
    assert u[3].item() == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_any_theta_gives_a_rising_curve_from_0_to_1(seed):
    model = ToneCurve()
    with torch.no_grad():
        model.theta.copy_(3 * torch.randn(K, generator=torch.Generator().manual_seed(seed)))
    y = model(_sweep()).flatten()
    assert y[0].item() == 0.0
    assert y[-1].item() == pytest.approx(1.0, abs=1e-6)
    assert (y.diff() >= 0).all()


def test_matches_the_explainer_example():
    # FigJam "#109 色調曲線的原理": slopes 2.5 ... 0.3; DN at the end of the first segment maps to 0.3125.
    slopes = torch.tensor([2.5, 1.8, 1.2, 0.8, 0.6, 0.45, 0.35, 0.3])
    model = ToneCurve()
    with torch.no_grad():
        model.theta.copy_(slopes.log())
    first_knot = LOG_KNEE * math.expm1(math.log1p(FULL_SCALE / LOG_KNEE) / K)
    dn = torch.tensor([first_knot, LOG_KNEE * math.expm1(7 * math.log1p(FULL_SCALE / LOG_KNEE) / K)])
    y = model(dn.view(1, 1, 1, 2)).flatten()
    assert y[0].item() == pytest.approx(0.3125, abs=1e-5)
    assert y[1].item() == pytest.approx(0.9625, abs=1e-5)


def test_knots_from_theta():
    knots = curve_knots(torch.zeros(1, K, 1, 1)).flatten()
    assert torch.allclose(knots, torch.arange(K + 1) / K)


def test_apply_curve_interpolates_between_knots():
    knots = torch.tensor([0.0, 0.6, 1.0]).view(1, 3, 1, 1)
    u = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]).view(1, 1, 1, 5)
    assert torch.allclose(apply_curve(u, knots).flatten(), torch.tensor([0.0, 0.3, 0.6, 0.8, 1.0]))


def test_constant_map_equals_global_theta():
    theta = torch.randn(K, generator=torch.Generator().manual_seed(3))
    dn = _sweep(64).expand(2, 3, 4, 64).contiguous()
    with_map = ToneCurve()(dn, theta.view(1, K, 1, 1).expand(2, K, 2, 5))
    global_model = ToneCurve()
    with torch.no_grad():
        global_model.theta.copy_(theta)
    assert torch.allclose(with_map, global_model(dn), atol=1e-6)


def test_map_cells_keep_their_own_curves_and_blend_between():
    dark, bright = torch.zeros(K), torch.zeros(K)
    dark[0], bright[-1] = 2.0, 2.0
    theta_map = torch.stack([dark, bright], dim=0).T.reshape(1, K, 1, 2)
    model = ToneCurve()
    dn = torch.full((1, 1, 1, 8), 1_000.0)
    y = model(dn, theta_map).flatten()
    one = ToneCurve()
    with torch.no_grad():
        one.theta.copy_(dark)
    left = one(dn[..., :1]).item()
    with torch.no_grad():
        one.theta.copy_(bright)
    right = one(dn[..., :1]).item()
    assert y[0].item() == pytest.approx(left, abs=1e-6)
    assert y[-1].item() == pytest.approx(right, abs=1e-6)
    assert (y.diff() <= 0).all() and left > right


def test_negative_input_is_black():
    assert ToneCurve()(torch.full((1, 3, 2, 2), -10.0)).abs().max() == 0


def test_bad_shapes_are_rejected():
    model = ToneCurve()
    with pytest.raises(ValueError):
        model(torch.zeros(3, 4, 4))
    with pytest.raises(ValueError):
        model(torch.zeros(1, K + 2, 4, 4))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 4, 4), torch.zeros(1, K - 1, 2, 2))
    with pytest.raises(ValueError):
        model(torch.zeros(2, 3, 4, 4), torch.zeros(1, K, 2, 2))
    with pytest.raises(ValueError):
        ToneCurve(segments=0)


def test_gradients():
    g = torch.Generator().manual_seed(4)
    # Keep the input away from knots, where the slope jumps.
    u = (torch.arange(12, dtype=torch.float64) + 0.37) / 12
    dn = (LOG_KNEE * torch.expm1(u * math.log1p(FULL_SCALE / LOG_KNEE))).view(1, 3, 2, 2).requires_grad_()
    theta = (0.5 * torch.randn(K, generator=g)).double().requires_grad_()
    theta_map = (0.5 * torch.randn((1, K, 2, 3), generator=g)).double().requires_grad_()

    def run(dn, theta, theta_map):
        knots = curve_knots(theta.view(1, K, 1, 1) + theta_map)
        knots = torch.nn.functional.interpolate(knots, size=(2, 2), mode="bilinear", align_corners=False)
        return apply_curve(log_encode(dn), knots)

    assert torch.autograd.gradcheck(run, (dn, theta, theta_map))


def test_module_parameter_gets_a_gradient():
    model = ToneCurve()
    model(_sweep(256)).square().mean().backward()
    assert model.theta.grad is not None and model.theta.grad.abs().sum() > 0


@pytest.mark.gpu
def test_cpu_and_gpu_agree():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    g = torch.Generator().manual_seed(5)
    dn = torch.rand((2, 3, 64, 96), generator=g) ** 4 * FULL_SCALE
    theta_map = torch.randn((2, K, 4, 6), generator=g)
    model = ToneCurve()
    cpu = model(dn, theta_map)
    gpu = model.cuda()(dn.cuda(), theta_map.cuda()).cpu()
    assert torch.allclose(gpu, cpu, atol=1e-5)


@pytest.mark.gpu
def test_autocast_does_not_lower_precision():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    from rmvaes.raw_denoise import RawDenoiser

    g = torch.Generator().manual_seed(6)
    dn = (torch.rand((1, 3, 64, 96), generator=g) ** 4 * FULL_SCALE).cuda()
    planes = (torch.rand((1, 4, 64, 96), generator=g) ** 4 * FULL_SCALE).cuda()
    tone, denoiser = ToneCurve().cuda(), RawDenoiser().cuda()
    theta_map = torch.randn((1, K, 4, 6), generator=g).cuda()
    log_map = torch.randn((1, 1, 4, 6), generator=g).cuda()
    plain = tone(dn, theta_map), denoiser(planes, log_map)
    with torch.autocast("cuda", dtype=torch.float16):
        mixed = tone(dn, theta_map), denoiser(planes, log_map)
    for a, b in zip(plain, mixed, strict=True):
        assert b.dtype == torch.float32
        assert torch.equal(a, b)


def test_nan_input_gives_nan_without_indexing_out_of_bounds():
    # Ultralytics warms a model up with torch.empty, whose garbage can hold NaN.
    dn = torch.tensor([float("nan"), 1_000.0]).view(1, 1, 1, 2)
    y = ToneCurve()(dn, torch.zeros(1, K, 1, 1)).flatten()
    assert torch.isnan(y[0]) and torch.isfinite(y[1])
