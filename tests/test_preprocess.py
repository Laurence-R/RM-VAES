"""Learnable preprocessing of ROD Bayer planes: denoise, half_rgb, tone curve, parameter predictor (#121)."""

import pytest
import torch

from rmvaes.detector_input import CODE_MAX, SQRT_SCALE
from rmvaes.preprocess import ParamPredictor, RodPreprocessor, half_rgb
from rmvaes.raw_denoise import relative_guided_filter
from rmvaes.tone_curve import log_encode


def _codes(shape=(2, 4, 64, 96), seed: int = 0) -> torch.Tensor:
    """Square-root PNG codes over 65535 of noisy planes from 10 DN to about 1M DN."""
    g = torch.Generator().manual_seed(seed)
    level = 10 ** (1 + 5 * torch.rand((shape[0], 1, shape[2] // 16, shape[3] // 16), generator=g))
    level = torch.nn.functional.interpolate(level, size=shape[2:], mode="nearest").expand(shape)
    dn = (level + level.sqrt() * torch.randn(shape, generator=g)).clamp_min(0)
    return (SQRT_SCALE * dn.sqrt()).round() / CODE_MAX


def test_half_rgb_averages_the_greens():
    planes = torch.arange(4.0).view(1, 4, 1, 1)
    assert half_rgb(planes).flatten().tolist() == [0.0, 1.5, 3.0]


def test_starts_as_the_log_input_of_the_denoised_frame():
    x = _codes()
    dn = (x * (CODE_MAX / SQRT_SCALE)) ** 2
    want = log_encode(half_rgb(relative_guided_filter(dn, 1.0)))
    assert torch.allclose(RodPreprocessor()(x), want, atol=1e-6)


def test_predictor_starts_at_zero_so_both_modes_agree():
    x = _codes()
    fixed, predicted = RodPreprocessor(), RodPreprocessor(predict=True)
    assert torch.equal(fixed(x), predicted(x))
    maps = predicted.predictor(torch.rand(2, 4, 64, 100))
    assert maps.shape == (2, 9, 4, 7)
    assert maps.abs().max() == 0


def test_gradients_reach_every_parameter():
    model = RodPreprocessor(predict=True)
    with torch.no_grad():  # move the head off zero so the predictor's body gets a gradient too
        model.predictor.head.weight.normal_(std=0.01)
    model(_codes()).square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and param.grad.abs().sum() > 0, name


def test_predicted_maps_change_the_output_locally():
    model = RodPreprocessor(predict=True)
    x = _codes()
    base = model(x)
    with torch.no_grad():
        model.predictor.head.bias[1] = 2.0  # raise the first tone segment everywhere
    assert (model(x) >= base - 1e-6).all() and (model(x) > base).any()


def test_fp16_model_still_computes_in_fp32():
    x = _codes()
    model = RodPreprocessor(predict=True)
    want = model(x)
    half = model.half()
    got = half(x.half())
    assert got.dtype == torch.float16
    assert torch.isfinite(got).all()
    assert (got.float() - want).abs().max() < 2e-3


def test_rejects_other_channel_counts():
    with pytest.raises(ValueError):
        RodPreprocessor()(torch.zeros(1, 3, 32, 32))


def test_predictor_shapes_for_odd_sizes():
    maps = ParamPredictor(stride=16)(torch.rand(1, 4, 33, 47))
    assert maps.shape == (1, 9, 3, 3)


@pytest.mark.gpu
def test_cpu_and_gpu_agree_with_autocast():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    model = RodPreprocessor(predict=True)
    with torch.no_grad():
        model.predictor.head.weight.normal_(std=0.05)
    x = _codes()
    cpu = model(x)
    model = model.cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        gpu = model(x.cuda())
    assert gpu.dtype == torch.float32
    assert torch.allclose(gpu.cpu(), cpu, atol=1e-4)


def test_checkpointing_gives_the_same_output_and_gradients():
    x = _codes()
    grads = []
    for checkpointed in (True, False):
        torch.manual_seed(0)
        pre = RodPreprocessor(predict=True, checkpointed=checkpointed).train()
        torch.nn.init.normal_(pre.predictor.head.weight, std=0.1)
        pre.tone.theta.data = torch.linspace(-1, 1, pre.tone.segments)
        out = pre(x)
        (out * torch.linspace(0, 1, out.numel()).view_as(out)).sum().backward()
        grads.append((out.detach(), [p.grad.clone() for p in pre.parameters()]))
    (out_a, grad_a), (out_b, grad_b) = grads
    assert torch.equal(out_a, out_b)
    assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-7) for a, b in zip(grad_a, grad_b, strict=True))
