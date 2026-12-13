"""RM-VAES high-bit-depth preprocessing graph (#43).

    RAW_dark (BT.709-encoded) → linearize → noise estimate → denoise
        ├─ high-bit-depth CLAHE ─────────────────────────────┐
        ├─ dark segmentation → bilinear soft weight W ───────┼─ fusion → BT.709 encode
        │  (or an Otsu threshold on luminance, #58)          │   with W' = W × (1 − M)
        └─ (optional) object protector → object mask M ──────┘

The network only draws the dark-region weight; pixels are changed by the
denoiser and the CLAHE. Fusion is ``O = I · (1 − W) + I_CLAHE · W`` on the
denoised linear image ``I``, with ``W`` the dark-class probability of the
segmenter, restored to full size by bilinear interpolation (no Gaussian blur,
no Reinhard or Linear tone mapping). The output stays high bit depth: float
RGB in ``[0, 1]``, BT.709-encoded like ``RAW_dark``, for the HBD detector.

On CUDA the CLAHE and the segmentation run on two streams after the shared
denoise, and the object protector (#57), when given, on a third that starts
once the segmentation stream has encoded its input. None of them copies to
the host, so all are queued from the calling thread. :func:`process_batch` is the single entry point; the
``process_batch_*`` helpers are thin views of it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from ultralytics import YOLO

from rmvaes.clahe import clahe_hbd
from rmvaes.denoise import denoise, noise_params, reliable
from rmvaes.encoding import decode_tensor, encode_tensor
from rmvaes.enhance import fuse_hdr_gpu
from rmvaes.noise import NoiseFit
from rmvaes.noise_gpu import estimate_noise_fast
from rmvaes.protector import Protector, detect_objects
from rmvaes.segmenter import extract_dark_weights
from rmvaes.threshold import otsu_weights

STAGE_NAMES = (
    "Linearize",
    "Noise Estimation",
    "Denoise",
    "Dark Segmentation",
    "Object Protection",
    "CLAHE",
    "Fusion",
)
"""Keys of :attr:`PipelineResult.stages`, in graph order."""

WEIGHT_SOURCES = ("segmenter", "otsu", "uniform")
"""Where the dark weight ``W`` comes from: the HBD segmenter, or an Otsu threshold on luminance (#58)."""

_BRANCH_STREAMS: dict[str, tuple[torch.cuda.Stream, torch.cuda.Stream, torch.cuda.Stream]] = {}
_BRANCH_POOLS: dict[str, torch.cuda.MemPool] = {}


class NoiseParams(NamedTuple):
    """Per-image, per-channel noise model of a batch, as :func:`rmvaes.denoise.denoise` takes it.

    Attributes:
        a: Shape ``(N, 3)``.
        b: Shape ``(N, 3)``.
        valid: Shape ``(N,)``, bool. ``False`` where the noise could not be
            estimated; those images are passed through undenoised.
    """

    a: torch.Tensor
    b: torch.Tensor
    valid: torch.Tensor


class PipelineResult(NamedTuple):
    """Output of one :func:`process_batch` call.

    Attributes:
        fused: High-bit-depth RGB of shape (N, 3, H, W), float32 in ``[0, 1]``, BT.709-encoded.
        clahe: BT.709-encoded CLAHE branch, or ``None`` without previews.
        mask: Fusion weight of shape (N, 1, H, W), 1 = dark (``W'`` with a
            protector), or ``None`` without previews.
        noise: The noise parameters used, or ``None`` without denoising. Pass
            them back as ``noise=`` to reuse them on later frames of the same video.
        stages: Stage name to milliseconds. Empty unless profiling on CUDA.
        wall_ms: End-to-end GPU wall-clock time, or ``None`` unless profiling on CUDA.
        objects: Object mask ``M`` of the protector, shape (N, 1, H, W), or
            ``None`` without previews or without a protector.
    """

    fused: torch.Tensor
    clahe: torch.Tensor | None
    mask: torch.Tensor | None
    noise: NoiseParams | None
    stages: dict[str, float]
    wall_ms: float | None
    objects: torch.Tensor | None = None


def estimate_noise_params(
    linear: torch.Tensor,
    estimator: Callable[[torch.Tensor], list[list[NoiseFit] | None]] = estimate_noise_fast,
) -> NoiseParams:
    """Estimate each image's noise on its device and turn it into denoiser parameters.

    Args:
        linear: Linear RGB batch, shape (N, 3, H, W).
        estimator: The pipeline's fast estimate (#59), or for comparison
            :func:`rmvaes.noise_gpu.estimate_noise_batch`, the full one.

    Returns:
        noise: Parameters on ``linear``'s device. Images whose noise cannot be
            estimated, or where no channel's fit is reliable, get
            ``valid = False`` and harmless placeholder values. Unreliable
            channels of the other images borrow from the reliable ones
            (:func:`rmvaes.denoise.noise_params`).
    """
    fits = estimator(linear)
    valid = [image is not None and any(reliable(fit) for fit in image) for image in fits]
    placeholder = _placeholder_fits(linear.shape[1])
    a, b = noise_params([image if ok else placeholder for image, ok in zip(fits, valid)])
    device = linear.device
    return NoiseParams(a.to(device), b.to(device), torch.tensor(valid, device=device))


def _placeholder_fits(channels: int) -> list[NoiseFit]:
    """Stand-in fits for an image without a noise estimate; its output is discarded.

    Args:
        channels: Number of channels.

    Returns:
        fits: Gaussian noise of variance 1 in every channel.
    """
    one = np.ones(1)
    return [NoiseFit(a=0.0, b=1.0, r2=0.0, error=0.0, means=one, variances=one, counts=one, kept=one > 0)] * channels


def _denoise(linear: torch.Tensor, noise: NoiseParams) -> torch.Tensor:
    """Denoise the images that have a noise estimate; pass the others through.

    Args:
        linear: Linear RGB batch.
        noise: Parameters for this batch.

    Returns:
        denoised: Same shape as ``linear``.
    """
    smooth = denoise(linear, noise.a, noise.b)
    return torch.where(noise.valid[:, None, None, None], smooth, linear)


def _branch_pool(device: torch.device, branch: str) -> torch.cuda.MemPool:
    """Return a branch stream's private caching pool.

    The default pool recycles a block onto whichever stream allocates next and
    makes that stream wait for the previous one. CLAHE and the segmenter would
    then run one after the other. Private pools for the segmentation and the
    protector streams keep their blocks off that queue.

    Args:
        device: CUDA device that owns the pool.
        branch: ``"mask"`` or ``"protect"``.

    Returns:
        pool: Cached memory pool for this device and branch.
    """
    key = f"{device}:{branch}"
    pool = _BRANCH_POOLS.get(key)
    if pool is None:
        pool = torch.cuda.MemPool()
        _BRANCH_POOLS[key] = pool
    return pool


def _branch_streams(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream, torch.cuda.Stream]:
    """Return the reused CLAHE, segmentation and protector streams for a CUDA device.

    Args:
        device: CUDA device that owns the streams.

    Returns:
        streams: ``(clahe_stream, mask_stream, protect_stream)``.
    """
    key = str(device)
    streams = _BRANCH_STREAMS.get(key)
    if streams is None:
        streams = tuple(torch.cuda.Stream(device=device) for _ in range(3))
        _BRANCH_STREAMS[key] = streams
    return streams


def _open_span(profile: bool, stream: torch.cuda.Stream) -> tuple[torch.cuda.Event | None, torch.cuda.Event | None]:
    """Record a start event on ``stream`` when profiling.

    Args:
        profile: Whether this call should keep CUDA events.
        stream: Stream whose later kernels belong to the span.

    Returns:
        bounds: Start and end events. Both are ``None`` when not profiling.
    """
    if not profile:
        return None, None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    return start, end


def _close_span(end: torch.cuda.Event | None, stream: torch.cuda.Stream) -> None:
    """Record the end event after the kernels queued so far.

    Args:
        end: End event from :func:`_open_span`, or ``None``.
        stream: Stream the span was started on.
    """
    if end is not None:
        end.record(stream)


def _elapsed_ms(start: torch.cuda.Event | None, end: torch.cuda.Event | None) -> float:
    """Read a recorded span after the device has been synchronized.

    Args:
        start: Span start event.
        end: Span end event.

    Returns:
        elapsed_ms: GPU time in milliseconds.
    """
    if start is None or end is None:
        return 0.0
    return float(start.elapsed_time(end))


def _denoise_stage(linear: torch.Tensor, noise: NoiseParams | None, denoise: bool) -> tuple[torch.Tensor, NoiseParams | None]:
    """Estimate the noise when needed and denoise, or pass the batch through.

    Args:
        linear: Linear RGB batch.
        noise: Parameters to reuse, or ``None`` to estimate them.
        denoise: ``False`` skips both the estimate and the denoiser.

    Returns:
        denoised: The batch the branches read.
        noise: The parameters used, ``None`` without denoising.
    """
    if not denoise:
        return linear, None
    if noise is None:
        noise = estimate_noise_params(linear)
    return _denoise(linear, noise), noise


def _dark_weight(encoded: torch.Tensor, denoised: torch.Tensor, model: YOLO | None, weight_source: str) -> torch.Tensor:
    """The dark weight ``W`` on the current stream.

    Args:
        encoded: Denoised BT.709-encoded RGB, the segmenter's input.
        denoised: Denoised linear RGB, the threshold's input.
        model: HBD segmenter; unused for ``"otsu"`` and ``"uniform"``.
        weight_source: One of :data:`WEIGHT_SOURCES`.

    Returns:
        weight: Shape ``(N, 1, H, W)``, 1 = dark.
    """
    if weight_source == "otsu":
        return otsu_weights(denoised)
    if weight_source == "uniform":
        return torch.ones_like(denoised[:, :1])
    return extract_dark_weights(encoded, model)


def _process_batch_sequential(
    hdr_batch: torch.Tensor,
    model: YOLO | None,
    noise: NoiseParams | None,
    previews: bool,
    denoise: bool = True,
    protector: Protector | None = None,
    weight_source: str = "segmenter",
) -> PipelineResult:
    """Run the preprocessing graph on one stream.

    This is the numerical reference for the two-stream path.

    Args:
        hdr_batch: BT.709-encoded RGB tensor of shape (N, 3, H, W), e.g. ``RAW_dark / 65535``.
        model: High-bit-depth dark-region segmenter on the same (CUDA) device.
        noise: Noise parameters to reuse, or ``None`` to estimate them.
        previews: Also return the CLAHE branch and the dark-region weight.
        denoise: ``False`` skips the noise estimate and the denoiser.
        protector: Object protector, or ``None`` to fuse with ``W`` itself.
        weight_source: One of :data:`WEIGHT_SOURCES`.

    Returns:
        result: Fused image, optional previews, the noise parameters, and no timing.
    """
    linear = decode_tensor(hdr_batch.float())
    denoised, noise = _denoise_stage(linear, noise, denoise)
    encoded = encode_tensor(denoised)
    weight = _dark_weight(encoded, denoised, model, weight_source)
    objects = detect_objects(encoded, protector).mask if protector is not None else None
    clahe = clahe_hbd(denoised)
    if objects is not None:
        weight = weight * (1 - objects)
    fused = encode_tensor(fuse_hdr_gpu(clahe, denoised, weight))
    if not previews:
        return PipelineResult(fused, None, None, noise, {}, None)
    return PipelineResult(fused, encode_tensor(clahe), weight, noise, {}, None, objects)


def _process_batch_cuda(
    hdr_batch: torch.Tensor,
    model: YOLO | None,
    noise: NoiseParams | None,
    profile: bool,
    previews: bool,
    denoise: bool = True,
    protector: Protector | None = None,
    weight_source: str = "segmenter",
) -> PipelineResult:
    """Denoise on the caller stream, overlap CLAHE, segmentation and protection, then fuse.

    Args:
        hdr_batch: BT.709-encoded RGB tensor of shape (N, 3, H, W) on CUDA.
        model: High-bit-depth dark-region segmenter on the same device.
        noise: Noise parameters to reuse, or ``None`` to estimate them. The
            estimate copies 16 bins per channel to the host and waits for them.
        profile: Record per-stage and wall-clock CUDA events.
        previews: Also return the CLAHE branch and the dark-region weight.
        denoise: ``False`` skips the noise estimate and the denoiser.
        protector: Object protector, or ``None`` to fuse with ``W`` itself.
        weight_source: One of :data:`WEIGHT_SOURCES`.

    Returns:
        result: Fused image, optional previews, the noise parameters, and optional timing.
    """
    device = hdr_batch.device
    current = torch.cuda.current_stream(device)
    clahe_stream, mask_stream, protect_stream = _branch_streams(device)
    wall_start, wall_end = _open_span(profile, current)

    linear_start, linear_end = _open_span(profile, current)
    linear = decode_tensor(hdr_batch.float())
    _close_span(linear_end, current)
    noise_start, noise_end = _open_span(profile, current)
    if denoise and noise is None:
        noise = estimate_noise_params(linear)
    _close_span(noise_end, current)
    denoise_start, denoise_end = _open_span(profile, current)
    denoised, noise = _denoise_stage(linear, noise, denoise)
    _close_span(denoise_end, current)

    clahe_stream.wait_stream(current)
    mask_stream.wait_stream(current)
    with torch.cuda.stream(mask_stream), torch.cuda.use_mem_pool(_branch_pool(device, "mask")):
        seg_start, seg_end = _open_span(profile, mask_stream)
        encoded = encode_tensor(denoised)
        encoded_ready = torch.cuda.Event()
        encoded_ready.record(mask_stream)
        weight = _dark_weight(encoded, denoised, model, weight_source)
        _close_span(seg_end, mask_stream)
    objects = None
    protect_start = protect_end = None
    if protector is not None:
        protect_stream.wait_event(encoded_ready)
        with torch.cuda.stream(protect_stream), torch.cuda.use_mem_pool(_branch_pool(device, "protect")):
            protect_start, protect_end = _open_span(profile, protect_stream)
            objects = detect_objects(encoded, protector).mask
            _close_span(protect_end, protect_stream)
        encoded.record_stream(protect_stream)
    with torch.cuda.stream(clahe_stream):
        clahe_start, clahe_end = _open_span(profile, clahe_stream)
        clahe = clahe_hbd(denoised)
        _close_span(clahe_end, clahe_stream)
    denoised.record_stream(mask_stream)
    denoised.record_stream(clahe_stream)

    current.wait_stream(clahe_stream)
    current.wait_stream(mask_stream)
    clahe.record_stream(current)
    weight.record_stream(current)
    if objects is not None:
        current.wait_stream(protect_stream)
        objects.record_stream(current)

    fuse_start, fuse_end = _open_span(profile, current)
    if objects is not None:
        weight = weight * (1 - objects)
    fused = encode_tensor(fuse_hdr_gpu(clahe, denoised, weight))
    _close_span(fuse_end, current)
    _close_span(wall_end, current)
    clahe_preview = encode_tensor(clahe) if previews else None
    mask = weight if previews else None
    object_preview = objects if previews else None

    if not profile:
        return PipelineResult(fused, clahe_preview, mask, noise, {}, None, object_preview)
    wall_end.synchronize()
    stages = {
        "Linearize": _elapsed_ms(linear_start, linear_end),
        "Noise Estimation": _elapsed_ms(noise_start, noise_end),
        "Denoise": _elapsed_ms(denoise_start, denoise_end),
        "Dark Segmentation": _elapsed_ms(seg_start, seg_end),
        "Object Protection": _elapsed_ms(protect_start, protect_end),
        "CLAHE": _elapsed_ms(clahe_start, clahe_end),
        "Fusion": _elapsed_ms(fuse_start, fuse_end),
    }
    return PipelineResult(fused, clahe_preview, mask, noise, stages, _elapsed_ms(wall_start, wall_end), object_preview)


def process_batch(
    hdr_batch: torch.Tensor,
    model: YOLO | None,
    *,
    noise: NoiseParams | None = None,
    profile: bool = False,
    previews: bool = False,
    denoise: bool = True,
    protector: Protector | None = None,
    weight_source: str = "segmenter",
) -> PipelineResult:
    """Run the full high-bit-depth preprocessing graph on one batch.

    Args:
        hdr_batch: BT.709-encoded RGB tensor of shape (N, 3, H, W), float in ``[0, 1]``,
            on ``model``'s device; for LOD, ``RAW_dark / 65535``.
        model: High-bit-depth dark-region segmenter (default
            :data:`rmvaes.paths.SEGMENTER_WEIGHTS`) on the same device; may be
            ``None`` with ``weight_source="otsu"`` or ``"uniform"``.
        noise: Noise parameters from an earlier call to reuse (for example on the
            next frames of a video), or ``None`` to estimate them for this batch.
        profile: Record per-stage CUDA events. Ignored off CUDA.
        previews: Also return the CLAHE branch and the dark-region weight.
        denoise: ``False`` skips the noise estimate and the denoiser, so CLAHE
            and the segmenter read the linear input (the #59 ablation).
        protector: Object protector from :func:`rmvaes.protector.load_protector`;
            objects it finds are taken out of the weight, ``W' = W × (1 − M)``
            (the #57 ablation). ``None`` fuses with ``W``.
        weight_source: ``"segmenter"`` takes ``W`` from the segmenter;
            ``"otsu"`` from an Otsu threshold on the denoised luminance (the #58
            ablation, :func:`rmvaes.threshold.otsu_weights`); ``"uniform"`` sets
            ``W = 1`` everywhere, a control that enhances the whole frame (#91).

    Returns:
        result: See :class:`PipelineResult`. The fused image is identical
        whichever of ``profile`` and ``previews`` is set.

    Raises:
        ValueError: ``noise`` is given with ``denoise=False``, ``weight_source``
            is unknown, or the segmenter is missing.
    """
    if not denoise and noise is not None:
        raise ValueError("不降噪時不能傳入 noise")
    if weight_source not in WEIGHT_SOURCES:
        raise ValueError(f"weight_source 必須是 {WEIGHT_SOURCES} 之一，收到 {weight_source!r}")
    if weight_source == "segmenter" and model is None:
        raise ValueError("weight_source='segmenter' 需要分割模型")
    if hdr_batch.device.type != "cuda":
        return _process_batch_sequential(hdr_batch, model, noise, previews, denoise, protector, weight_source)
    return _process_batch_cuda(
        hdr_batch, model, noise, profile=profile, previews=previews, denoise=denoise, protector=protector,
        weight_source=weight_source,
    )


def process_batch_gpu(
    hdr_batch: torch.Tensor,
    model: YOLO | None,
    denoise: bool = True,
    protector: Protector | None = None,
    weight_source: str = "segmenter",
) -> torch.Tensor:
    """Return only the fused batch. See :func:`process_batch`."""
    return process_batch(hdr_batch, model, denoise=denoise, protector=protector, weight_source=weight_source).fused


def process_batch_profiled(
    hdr_batch: torch.Tensor,
    model: YOLO,
    noise: NoiseParams | None = None,
) -> tuple[torch.Tensor, dict[str, float], float]:
    """Run the CUDA graph and return per-stage times plus wall-clock time.

    Stage times of the two branches overlap. Wall-clock time is the number to
    compare with the 30 ms budget.

    Args:
        hdr_batch: BT.709-encoded RGB tensor of shape (N, 3, H, W) on CUDA.
        model: High-bit-depth dark-region segmenter on the same device.
        noise: Noise parameters to reuse, or ``None`` to estimate them.

    Returns:
        fused: High-bit-depth RGB tensor.
        stages: Stage name to milliseconds.
        wall_ms: End-to-end GPU wall-clock time in milliseconds.

    Raises:
        RuntimeError: The batch is not on a CUDA device.
    """
    if hdr_batch.device.type != "cuda":
        raise RuntimeError("process_batch_profiled 需要 CUDA，才能用 CUDA Event 計時。")
    result = process_batch(hdr_batch, model, noise=noise, profile=True)
    return result.fused, result.stages, float(result.wall_ms or 0.0)


def process_batch_show(
    hdr_batch: torch.Tensor,
    model: YOLO,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the same fusion as :func:`process_batch_gpu` and keep two preview images.

    Args:
        hdr_batch: BT.709-encoded RGB tensor of shape (N, 3, H, W) on ``model``'s device.
        model: High-bit-depth dark-region segmenter on the same device.

    Returns:
        fused: High-bit-depth RGB tensor of shape (N, 3, H, W).
        clahe: BT.709-encoded CLAHE branch, same shape.
        weight: Dark-region weight of shape (N, 1, H, W), 1 = dark.
    """
    result = process_batch(hdr_batch, model, previews=True)
    return result.fused, result.clahe, result.mask
