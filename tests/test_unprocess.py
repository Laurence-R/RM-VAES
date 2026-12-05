"""Inverse ISP from sRGB to LOD ``RAW_dark``."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmvaes.encoding import decode
from rmvaes.unprocess import (
    Conditions,
    add_bayer_noise,
    apply_matrix,
    camera_matrices,
    demosaic,
    inverse_smoothstep,
    lod_color_matrix,
    luminance_median,
    measure_conditions,
    mosaic,
    sensor_noise,
    smoothstep,
    srgb_to_linear,
    to_uint16,
    unprocess,
)

WARM = (1.3, 1.0, 1.6)


def _photo(height=96, width=128, seed=0, texture=0.02) -> torch.Tensor:
    """sRGB test image: colour gradients plus uniform texture of amplitude ``texture``."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    base = torch.stack([0.2 + 0.6 * xx, 0.3 + 0.5 * yy, 0.6 - 0.4 * xx * yy])
    return (base + texture * torch.rand(3, height, width, generator=g)).clamp(0, 1)[None]


def test_camera_matrices_follow_libraw():
    cam_rgb, rgb_cam = camera_matrices()
    assert np.allclose(cam_rgb.sum(axis=1), 1)
    assert np.allclose(rgb_cam @ cam_rgb, np.eye(3))
    # The camera's own D65 white-balance multipliers, LibRaw's pre_mul, normalized to green.
    cam_xyz = np.array([6446, -366, -864, -4436, 12204, 2513, -952, 2496, 6348]).reshape(3, 3) / 10000
    from rmvaes.unprocess import SRGB_TO_XYZ

    pre_mul = 1 / (cam_xyz @ SRGB_TO_XYZ).sum(axis=1)
    assert pre_mul / pre_mul[1] == pytest.approx([2.2249, 1.0, 1.2612], abs=1e-4)


def test_curves_invert():
    y = torch.linspace(0, 1, 1001, dtype=torch.float64)
    assert torch.allclose(smoothstep(inverse_smoothstep(y)), y, atol=1e-12)
    # sRGB: the curve's two segments meet without a jump.
    assert srgb_to_linear(torch.tensor([0.04045])).item() == pytest.approx(((0.04045 + 0.055) / 1.055) ** 2.4, rel=1e-3)
    assert srgb_to_linear(torch.tensor([1.0])).item() == pytest.approx(1.0)


def test_color_matrix_keeps_white_only_without_white_balance():
    assert np.allclose(lod_color_matrix((1.0, 1.0, 1.0)), np.eye(3))
    white = lod_color_matrix(WARM) @ np.ones(3)
    # The camera sees white as green-heavy once white balance is undone.
    assert white[1] > white[0] and white[1] > white[2]
    batch = lod_color_matrix(torch.tensor([WARM, (1.0, 1.0, 1.0)]))
    assert batch.shape == (2, 3, 3)
    assert np.allclose(batch[0].numpy(), lod_color_matrix(WARM), atol=1e-6)


def test_apply_matrix_matches_einsum_per_pixel():
    x = _photo()
    m = lod_color_matrix(WARM)
    y = apply_matrix(x, m)
    pixel = x[0, :, 10, 20].double().numpy()
    assert np.allclose(y[0, :, 10, 20].numpy(), m @ pixel, atol=1e-6)


@pytest.mark.parametrize("method", ["directional", "chroma", "mhc", "bilinear"])
def test_demosaic_keeps_samples_and_flat_images(method):
    x = _photo(seed=1, texture=0.0)
    rgb = demosaic(mosaic(x), method)
    # Measured samples are unchanged.
    assert torch.allclose(mosaic(rgb), mosaic(x), atol=1e-6)
    flat = torch.tensor([0.2, 0.5, 0.3]).view(1, 3, 1, 1).expand(1, 3, 10, 14)
    assert torch.allclose(demosaic(mosaic(flat), method), flat, atol=1e-6)
    # Smooth content is reconstructed closely, borders included.
    assert (rgb - x).abs().max() < 0.03


def test_demosaic_correlates_the_channels_noise_like_ahd():
    """Red and blue noise ride on green's, as after LibRaw's AHD.

    Choosing a direction per pixel, as AHD does, keeps red and blue less
    correlated with each other than with green; LOD's real noise shows the same
    in camera space (#52).
    """
    g = torch.Generator().manual_seed(0)
    noise = 0.01 * torch.randn(1, 1, 200, 200, generator=g, dtype=torch.float64)
    corr = {m: torch.corrcoef(demosaic(noise, m)[0].flatten(1)) for m in ("directional", "chroma", "bilinear")}
    for method in ("directional", "chroma"):
        assert corr[method][0, 1] > 0.5 and corr[method][1, 2] > 0.5
    assert corr["directional"][0, 2] < 0.45 < corr["chroma"][0, 2]
    assert corr["bilinear"][0, 1].abs() < 0.2
    with pytest.raises(ValueError):
        demosaic(noise, "ahd")


def test_bayer_noise_follows_the_model():
    g = torch.Generator().manual_seed(0)
    clean = torch.full((2, 1, 200, 200), 0.2, dtype=torch.float64)
    a = torch.tensor([0.01, 0.004])
    b = torch.tensor([1e-4, -0.004 * 0.01])
    noisy = add_bayer_noise(clean, a, b, g)
    for i in range(2):
        offset = max(-b[i].item(), 0) / a[i].item()
        assert noisy[i].mean().item() == pytest.approx(0.2 + offset, abs=2e-3)
        assert noisy[i].var().item() == pytest.approx(a[i].item() * 0.2 + max(b[i].item(), 0), rel=0.05)


def test_sensor_noise_has_lods_resize_pattern():
    """LOD's 5.6x bilinear shrink mixes 2x2 sensor pixels with weights that repeat every 5 pixels.

    Real LOD frames show residual variance by ``x mod 5`` of about
    0.96 / 1.08 / 0.92 / 1.07 / 0.96; the simulation must have the same phases.
    """
    clean = torch.full((1, 3, 200, 300), 0.05)
    noisy = sensor_noise(clean, torch.tensor([0.02]), torch.tensor([0.0]), torch.Generator().manual_seed(0))[0, 1]
    residual = noisy - F.avg_pool2d(noisy[None, None], 3, stride=1, padding=1, count_include_pad=False)[0, 0]
    v = torch.stack([residual[:, p::5].pow(2).mean() for p in range(5)])
    v = v / v.mean()
    assert v[1] > v[0] and v[1] > v[2] and v[3] > v[2] and v[3] > v[4]
    # Clipping happens at sensor resolution, so after the shrink few pixels are exactly 0.
    assert (noisy == 0).float().mean() < 0.05


def test_unprocess_hits_the_target_brightness_without_noise():
    cond = [Conditions(wb=WARM, brightness=0.03, a=0.01, b=0.0)]
    out = unprocess(_photo(), cond, noise=False)
    assert out.shape == (1, 3, 96, 128)
    # Not exact: the colour matrix has negative terms and the result is clipped at 0, as LibRaw does.
    assert luminance_median(out).item() == pytest.approx(0.03, rel=1e-2)
    # Green dominates, as in LOD.
    assert out[:, 1].mean() > out[:, 0].mean() and out[:, 1].mean() > out[:, 2].mean()


def test_unprocess_is_reproducible_and_noisy():
    cond = [Conditions(wb=WARM, brightness=0.03, a=0.01, b=-1e-4)] * 2
    x = _photo().repeat(2, 1, 1, 1)
    first = unprocess(x, cond, generator=torch.Generator().manual_seed(5))
    second = unprocess(x, cond, generator=torch.Generator().manual_seed(5))
    assert torch.equal(first, second)
    assert not torch.equal(first[0], first[1])
    clean = unprocess(x, cond, noise=False)
    assert (first - clean).std() > 0.01
    assert 0 <= first.min() and first.max() <= 1


@pytest.mark.parametrize(
    ("wb", "brightness", "a"),
    [((1.3, 1.0, 1.6), 0.04, 0.02), ((1.0, 1.0, 1.0), 0.15, 0.05), ((1.6, 1.0, 1.2), 0.02, 0.005)],
)
def test_measure_conditions_recovers_the_synthesis(wb, brightness, a):
    """Synthesize a frame with known conditions, measure it back.

    The uncalibrated green-channel reading is off by demosaicing and by the
    clipping of negative ``rgb_cam`` results; the calibration removes both.
    """
    truth = Conditions(wb=wb, brightness=brightness, a=a, b=0.0)
    x = _photo(400, 600, texture=0.0)
    out = unprocess(x, [truth], generator=torch.Generator().manual_seed(0))[0].permute(1, 2, 0).double().numpy()
    measured = measure_conditions(out)
    assert measured is not None
    assert measured.brightness == pytest.approx(truth.brightness, rel=0.1)
    assert measured.a == pytest.approx(truth.a, rel=0.05)
    # Grey world sees the scene's own colour too: compare against the photo's colour times the illuminant.
    cam_rgb, _ = camera_matrices()
    photo = srgb_to_linear(inverse_smoothstep(x))[0].flatten(1).double().numpy()
    camera = cam_rgb @ photo.mean(axis=1)
    for c in (0, 2):
        assert measured.wb[c] == pytest.approx(camera[1] / camera[c] * wb[c], rel=0.15)


def test_to_uint16_matches_the_file_encoding():
    x = torch.rand(3, 8, 9, generator=torch.Generator().manual_seed(0))
    image = to_uint16(x)
    assert image.dtype == np.uint16 and image.shape == (8, 9, 3)
    back = decode(image.astype(np.float64) / 65535)
    assert np.allclose(back, x.permute(1, 2, 0).numpy(), atol=2e-4)


def test_unprocess_rejects_bad_input():
    with pytest.raises(ValueError):
        unprocess(torch.zeros(1, 1, 8, 8), [Conditions(WARM, 0.03, 0.01, 0.0)])
    with pytest.raises(ValueError):
        unprocess(torch.zeros(2, 3, 8, 8), [Conditions(WARM, 0.03, 0.01, 0.0)])


@pytest.mark.gpu
def test_cpu_and_gpu_agree_without_noise():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    cond = [Conditions(wb=WARM, brightness=0.03, a=0.01, b=0.0)]
    cpu = unprocess(_photo(), cond, noise=False)
    gpu = unprocess(_photo().cuda(), cond, noise=False).cpu()
    assert (gpu - cpu).abs().max().item() < 1e-5
