"""End-to-end pipeline checks that need CUDA, the TensorRT engine, and a sample image.

Skipped automatically when any of those is missing (for example in CI).
Run alone with ``uv run pytest -m gpu``.
"""

from pathlib import Path

import pytest
import torch

from rmvaes.paths import PROTECTOR_WEIGHTS, REPO_ROOT, SEGMENTER_WEIGHTS

pytestmark = pytest.mark.gpu

SAMPLES = sorted((REPO_ROOT / "input-images").glob("*.png"))[:2]
ENGINE = SEGMENTER_WEIGHTS.with_suffix(".engine")


@pytest.fixture(scope="module")
def setup():
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA")
    if not ENGINE.is_file():
        pytest.skip(f"缺少 {ENGINE.name}，先跑 scripts/export_engine.py")
    if not SAMPLES:
        pytest.skip("input-images/ 沒有樣本")
    from rmvaes import load_hdr_image, load_segmenter

    device = torch.device("cuda")
    model = load_segmenter().to(device)
    hdrs = [load_hdr_image(str(Path(p))).to(device) for p in SAMPLES]
    return model, hdrs


def test_two_stream_graph_equals_single_stream_reference(setup):
    from rmvaes.pipeline import _process_batch_sequential, process_batch

    model, hdrs = setup
    batch = hdrs[0].unsqueeze(0)
    with torch.inference_mode():
        reference = _process_batch_sequential(batch, model, None, previews=True)
        streamed = process_batch(batch, model, previews=True)
    assert torch.equal(streamed.noise.a, reference.noise.a)
    assert torch.equal(streamed.noise.b, reference.noise.b)
    assert torch.equal(streamed.fused, reference.fused)
    assert torch.equal(streamed.clahe, reference.clahe)
    assert torch.equal(streamed.mask, reference.mask)


def test_reused_noise_gives_the_same_output(setup):
    from rmvaes.pipeline import process_batch

    model, hdrs = setup
    batch = hdrs[0].unsqueeze(0)
    with torch.inference_mode():
        estimated = process_batch(batch, model)
        reused = process_batch(batch, model, noise=estimated.noise)
    assert torch.equal(estimated.fused, reused.fused)


def test_without_denoising_the_two_paths_agree_and_skip_the_estimate(setup):
    from rmvaes.pipeline import _process_batch_sequential, process_batch

    model, hdrs = setup
    batch = hdrs[0].unsqueeze(0)
    with torch.inference_mode():
        reference = _process_batch_sequential(batch, model, None, previews=False, denoise=False)
        streamed = process_batch(batch, model, denoise=False)
        denoised = process_batch(batch, model)
        with pytest.raises(ValueError):
            process_batch(batch, model, noise=denoised.noise, denoise=False)
    assert streamed.noise is None
    assert torch.equal(streamed.fused, reference.fused)
    assert not torch.equal(streamed.fused, denoised.fused)


@pytest.fixture(scope="module")
def protector(setup):
    engine = PROTECTOR_WEIGHTS.with_suffix(".engine")
    if not engine.is_file():
        pytest.skip(f"缺少 {engine.name}，先跑 scripts/export_engine.py --protector")
    from rmvaes.protector import load_protector

    return load_protector()


def test_protection_on_a_third_stream_equals_the_single_stream_reference(setup, protector):
    from rmvaes.pipeline import _process_batch_sequential, process_batch

    model, hdrs = setup
    batch = hdrs[0].unsqueeze(0)
    with torch.inference_mode():
        reference = _process_batch_sequential(batch, model, None, previews=True, protector=protector)
        streamed = process_batch(batch, model, previews=True, protector=protector)
        plain = process_batch(batch, model, previews=True)
    assert torch.equal(streamed.fused, reference.fused)
    assert torch.equal(streamed.mask, reference.mask)
    assert torch.equal(streamed.objects, reference.objects)
    assert float(streamed.objects.min()) >= 0 and float(streamed.objects.max()) <= 1
    assert torch.equal(streamed.mask, plain.mask * (1 - streamed.objects))
    assert plain.objects is None


def test_otsu_on_the_mask_stream_equals_the_single_stream_reference(setup, protector):
    from rmvaes.pipeline import _process_batch_sequential, process_batch

    _model, hdrs = setup
    batch = hdrs[0].unsqueeze(0)
    with torch.inference_mode():
        reference = _process_batch_sequential(batch, None, None, previews=True, protector=protector,
                                              weight_source="otsu")
        streamed = process_batch(batch, None, previews=True, protector=protector, weight_source="otsu")
    assert torch.equal(streamed.fused, reference.fused)
    assert torch.equal(streamed.mask, reference.mask)
    assert float(streamed.mask.min()) >= 0 and float(streamed.mask.max()) <= 1


def test_uniform_weight_leaves_only_the_objects_out(setup, protector):
    from rmvaes.pipeline import _process_batch_sequential, process_batch

    _model, hdrs = setup
    batch = hdrs[0].unsqueeze(0)
    with torch.inference_mode():
        reference = _process_batch_sequential(batch, None, None, previews=True, protector=protector,
                                              weight_source="uniform")
        streamed = process_batch(batch, None, previews=True, protector=protector, weight_source="uniform")
        plain = process_batch(batch, None, previews=True, weight_source="uniform")
    assert torch.equal(streamed.fused, reference.fused)
    assert torch.equal(streamed.mask, reference.mask)
    assert torch.equal(plain.mask, torch.ones_like(plain.mask))
    assert torch.equal(streamed.mask, 1 - streamed.objects)


def test_dark_weight_is_a_probability(setup):
    from rmvaes.pipeline import process_batch

    model, hdrs = setup
    with torch.inference_mode():
        mask = process_batch(hdrs[0].unsqueeze(0), model, previews=True).mask
    assert mask.shape == (1, 1, *hdrs[0].shape[-2:])
    assert float(mask.min()) >= 0 and float(mask.max()) <= 1


def test_profile_and_previews_do_not_change_output(setup):
    from rmvaes.pipeline import STAGE_NAMES, process_batch

    model, hdrs = setup
    batch = hdrs[0].unsqueeze(0)
    with torch.inference_mode():
        plain = process_batch(batch, model)
        profiled = process_batch(batch, model, profile=True, previews=True)
    assert torch.equal(plain.fused, profiled.fused)
    assert tuple(profiled.stages) == STAGE_NAMES
    assert profiled.wall_ms and profiled.wall_ms > 0
    assert plain.fused.min() >= 0 and plain.fused.max() <= 1
