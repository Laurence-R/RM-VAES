"""LOD dark / normal pairs: checks, noise without texture, Bayer slope, camera white balance."""

import numpy as np
import pytest
import torch

from rmvaes import pairs
from rmvaes.unprocess import Conditions, sensor_noise, unprocess


def _scene(height=240, width=360, seed=0, texture=0.0) -> np.ndarray:
    """Linear RGB scene: smooth gradients spanning a range of levels, plus optional fine texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
    base = np.stack([0.02 + 0.10 * xx, 0.05 + 0.25 * yy, 0.03 + 0.15 * xx * yy], axis=-1)
    return base * (1 + texture * rng.standard_normal((height, width, 1)))


def _noisy(clean: np.ndarray, a: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(clean + np.sqrt(a * clean) * rng.standard_normal(clean.shape), 0, 1)


def test_normal_id_is_the_previous_frame():
    assert pairs.normal_id("1000") == "999"


def test_check_pair_masks_motion_and_rejects_changed_light():
    clean = _scene()
    dark, normal = _noisy(clean, 0.002, 1), _noisy(clean, 0.0002, 2)
    check, valid = pairs.check_pair(dark, normal)
    assert check.usable and check.green_ratio == pytest.approx(1.0, abs=0.02) and check.valid > 0.9

    moved = dark.copy()
    moved[100:140, 150:200] = 0.6  # a car that drove through
    check, valid = pairs.check_pair(moved, normal)
    assert not valid[100:140, 150:200].any() and valid[:60, :60].all()

    check, _ = pairs.check_pair(dark * 1.3, normal)
    assert not check.usable
    with pytest.raises(ValueError):
        pairs.check_pair(dark, normal[:-1])


def test_pair_noise_separates_noise_from_texture():
    """Texture inflates a single-frame reading; the pair recovers the dark frame's own noise."""
    clean = _scene(texture=0.15)
    a_dark, a_normal = 0.002, 0.0003
    dark, normal = _noisy(clean, a_dark, 1), _noisy(clean, a_normal, 2)
    _, valid = pairs.check_pair(dark, normal)
    for channel in pairs.pair_noise(dark, normal, valid):
        assert channel.dark.a == pytest.approx(a_dark, rel=0.1)
        assert channel.single.a > 1.3 * a_dark
        assert np.median(channel.texture) > 0


def test_pair_noise_survives_a_channel_that_is_often_zero():
    """In dark LOD frames a tenth of the red channel is exactly 0, so quantile bins collapse."""
    clean = _scene()
    clean[:, :120, 0] = 0.0
    dark, normal = _noisy(clean, 0.002, 1), _noisy(clean, 0.0003, 2)
    _, valid = pairs.check_pair(dark, normal)
    noise = pairs.pair_noise(dark, normal, valid)
    assert noise[0].dark.a == pytest.approx(0.002, rel=0.15)


def test_bayer_slope_recovers_the_simulated_sensor():
    """A dark frame made by the sensor model gives back its slope, and the simulation then matches in every channel."""
    normal = _scene(seed=3)
    a_true = 0.01
    x = torch.from_numpy(normal).permute(2, 0, 1)[None].float()
    dark = sensor_noise(x, torch.tensor([a_true]), torch.tensor([0.0]), torch.Generator().manual_seed(7))
    dark = dark[0].permute(1, 2, 0).double().numpy()
    _, valid = pairs.check_pair(dark, normal)
    noise = pairs.pair_noise(dark, normal, valid)
    a = pairs.bayer_slope(normal, valid, noise[1].dark)
    assert a == pytest.approx(a_true, rel=0.05)
    ratio = pairs.simulated_noise_ratio(normal, valid, noise, a, seed=1)
    assert ratio.shape == (2, 3) and ratio.ravel() == pytest.approx([1] * 6, rel=0.1)


def test_camera_white_balance_undoes_unprocess():
    """Near-grey blocks of a photo give back the gains :func:`unprocess` divided by."""
    rng = np.random.default_rng(0)
    yy, xx = np.meshgrid(np.linspace(0, 1, 320), np.linspace(0, 1, 480), indexing="ij")
    grey = 0.2 + 0.6 * xx
    srgb = np.stack([grey + 0.05 * yy, grey, grey - 0.05 * yy], axis=-1) + 0.02 * rng.random((320, 480, 3))
    srgb = np.clip(srgb, 0, 1)
    wb = (1.8, 1.0, 1.5)
    raw = unprocess(torch.from_numpy(srgb).permute(2, 0, 1)[None].float(), [Conditions(wb, 0.05, 0.01, 0.0)], noise=False)
    raw = raw[0].permute(1, 2, 0).double().numpy()
    assert pairs.camera_white_balance(raw, srgb) == pytest.approx(wb, rel=0.02)
    assert pairs.camera_white_balance(raw[:40, :40], srgb[:40, :40]) is None


def test_luminance_quantiles_agree_between_arrays_and_tensors():
    image = _scene(seed=4)
    tensor = torch.from_numpy(image).permute(2, 0, 1)
    assert np.allclose(pairs.luminance_quantiles(image, (10, 50, 90)), pairs.luminance_quantiles(tensor, (10, 50, 90)), atol=1e-9)
