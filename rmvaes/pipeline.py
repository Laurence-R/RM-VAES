"""RM-VAES L-R preprocessing graph.

On CUDA the dark-mask branch (Linear TM → YOLO26-SEM-DARK → Gaussian blur)
and the CLAHE branch run on two streams. Fusion and Reinhard run on the
caller's stream after both finish. :func:`process_batch` is the single entry
point; the ``process_batch_*`` helpers are thin views of it.
"""

from __future__ import annotations

import threading
from typing import NamedTuple

import torch
from ultralytics import YOLO

from rmvaes.config import MASK_BLUR_SIGMA
from rmvaes.enhance import apply_clahe_gpu, blur_dark_mask_gpu, fuse_hdr_gpu
from rmvaes.segmenter import extract_dark_masks
from rmvaes.tonemap import linear_tm_gpu, reinhard_tm_gpu

STAGE_NAMES = (
    "Linear TM",
    "YOLO26-SEM-DARK",
    "CLAHE",
    "Gaussian Blur",
    "Fusion",
    "Reinhard TM",
)
"""Keys of :attr:`PipelineResult.stages`, in graph order."""

_BRANCH_STREAMS: dict[str, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}
_MASK_POOLS: dict[str, torch.cuda.MemPool] = {}


class PipelineResult(NamedTuple):
    """Output of one :func:`process_batch` call.

    Attributes:
        fused: Reinhard-mapped LDR RGB tensor of shape (N, 3, H, W).
        clahe: Display-only tone-mapped CLAHE branch, or ``None`` without previews.
        mask: Dark mask of shape (N, 1, H, W), 1 = low light, or ``None`` without previews.
        stages: Stage name to milliseconds. Empty unless profiling on CUDA.
        wall_ms: End-to-end GPU wall-clock time, or ``None`` unless profiling on CUDA.
    """

    fused: torch.Tensor
    clahe: torch.Tensor | None
    mask: torch.Tensor | None
    stages: dict[str, float]
    wall_ms: float | None


def _mask_pool(device: torch.device) -> torch.cuda.MemPool:
    """Return the mask stream's private caching pool.

    The default pool recycles a block onto whichever stream allocates next and
    makes that stream wait for the previous one. CLAHE and the segmenter would
    then run one after the other. A private pool keeps the mask blocks off that
    queue.

    Args:
        device: CUDA device that owns the pool.

    Returns:
        pool: Cached memory pool for this device.
    """
    key = str(device)
    pool = _MASK_POOLS.get(key)
    if pool is None:
        pool = torch.cuda.MemPool()
        _MASK_POOLS[key] = pool
    return pool


def _branch_streams(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    """Return the reused CLAHE stream and dark-mask stream for a CUDA device.

    Args:
        device: CUDA device that owns both streams.

    Returns:
        streams: ``(clahe_stream, mask_stream)``.
    """
    key = str(device)
    pair = _BRANCH_STREAMS.get(key)
    if pair is None:
        pair = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        _BRANCH_STREAMS[key] = pair
    return pair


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


def _process_batch_sequential(hdr_batch: torch.Tensor, model: YOLO, previews: bool) -> PipelineResult:
    """Run the preprocessing graph on one stream.

    CUDA uses this only as the numerical reference. The live path overlaps
    CLAHE with the dark-mask branch. Display previews are computed after fusion
    and are not fed back into it.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W).
        model: YOLO dark-region segmenter on the same device.
        previews: Also return a display-only CLAHE image and the dark mask.

    Returns:
        result: Fused image, optional previews, and no timing.
    """
    ldr_for_yolo = linear_tm_gpu(hdr_batch, gamma=1.0)
    dark_mask = extract_dark_masks(ldr_for_yolo, model)
    weight_map = blur_dark_mask_gpu(dark_mask, sigma=MASK_BLUR_SIGMA)
    clahe_hdr = apply_clahe_gpu(hdr_batch)
    fused_hdr = fuse_hdr_gpu(clahe_hdr, hdr_batch, weight_map)
    fused_ldr = reinhard_tm_gpu(fused_hdr, gamma=1.0)
    if not previews:
        return PipelineResult(fused_ldr, None, None, {}, None)
    clahe_vis = reinhard_tm_gpu(clahe_hdr, gamma=1.0)
    return PipelineResult(fused_ldr, clahe_vis, dark_mask, {}, None)


def _process_batch_cuda(
    hdr_batch: torch.Tensor,
    model: YOLO,
    profile: bool,
    previews: bool,
) -> PipelineResult:
    """Overlap CLAHE with dark-mask extraction, then fuse on the caller stream.

    The mask branch is Linear tone mapping, YOLO26-SEM-DARK, and the separable
    blur. CLAHE reads the original HDR and does not use the mask. Kornia's CLAHE
    holds the calling thread until its kernels finish, so the two branches run
    on two threads; each thread keeps its own CUDA stream. Fusion starts only
    after both streams finish.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W) on CUDA.
        model: YOLO dark-region segmenter on the same device.
        profile: Record per-stage and wall-clock CUDA events.
        previews: Also return the display-only CLAHE image and the dark mask.
            These are produced after the fused image and are not part of the timed graph.

    Returns:
        result: Fused image, optional previews, and optional timing.
    """
    device = hdr_batch.device
    current = torch.cuda.current_stream(device)
    clahe_stream, mask_stream = _branch_streams(device)
    wall_start, wall_end = _open_span(profile, current)
    clahe_stream.wait_stream(current)
    mask_stream.wait_stream(current)

    branch: dict[str, object] = {}

    def _run_mask_branch() -> None:
        try:
            with torch.cuda.stream(mask_stream), torch.cuda.use_mem_pool(_mask_pool(device)):
                linear_start, linear_end = _open_span(profile, mask_stream)
                ldr_for_yolo = linear_tm_gpu(hdr_batch, gamma=1.0)
                _close_span(linear_end, mask_stream)

                yolo_start, yolo_end = _open_span(profile, mask_stream)
                dark_mask = extract_dark_masks(ldr_for_yolo, model)
                _close_span(yolo_end, mask_stream)

                blur_start, blur_end = _open_span(profile, mask_stream)
                weight_map = blur_dark_mask_gpu(dark_mask, sigma=MASK_BLUR_SIGMA)
                _close_span(blur_end, mask_stream)
            branch["linear"] = (linear_start, linear_end)
            branch["yolo"] = (yolo_start, yolo_end)
            branch["blur"] = (blur_start, blur_end)
            branch["dark_mask"] = dark_mask
            branch["weight_map"] = weight_map
        except BaseException as exc:
            branch["error"] = exc

    worker = threading.Thread(target=_run_mask_branch)
    worker.start()
    try:
        with torch.cuda.stream(clahe_stream):
            clahe_start, clahe_end = _open_span(profile, clahe_stream)
            clahe_hdr = apply_clahe_gpu(hdr_batch)
            _close_span(clahe_end, clahe_stream)
    finally:
        worker.join()
    error = branch.get("error")
    if isinstance(error, BaseException):
        raise error
    linear_start, linear_end = branch["linear"]
    yolo_start, yolo_end = branch["yolo"]
    blur_start, blur_end = branch["blur"]
    dark_mask = branch["dark_mask"]
    weight_map = branch["weight_map"]

    current.wait_stream(clahe_stream)
    current.wait_stream(mask_stream)
    clahe_hdr.record_stream(current)
    weight_map.record_stream(current)

    fuse_start, fuse_end = _open_span(profile, current)
    fused_hdr = fuse_hdr_gpu(clahe_hdr, hdr_batch, weight_map)
    _close_span(fuse_end, current)
    reinhard_start, reinhard_end = _open_span(profile, current)
    fused_ldr = reinhard_tm_gpu(fused_hdr, gamma=1.0)
    _close_span(reinhard_end, current)
    _close_span(wall_end, current)
    clahe_vis = reinhard_tm_gpu(clahe_hdr, gamma=1.0) if previews else None
    mask = dark_mask if previews else None

    if not profile:
        return PipelineResult(fused_ldr, clahe_vis, mask, {}, None)
    wall_end.synchronize()
    stages = {
        "Linear TM": _elapsed_ms(linear_start, linear_end),
        "YOLO26-SEM-DARK": _elapsed_ms(yolo_start, yolo_end),
        "CLAHE": _elapsed_ms(clahe_start, clahe_end),
        "Gaussian Blur": _elapsed_ms(blur_start, blur_end),
        "Fusion": _elapsed_ms(fuse_start, fuse_end),
        "Reinhard TM": _elapsed_ms(reinhard_start, reinhard_end),
    }
    return PipelineResult(fused_ldr, clahe_vis, mask, stages, _elapsed_ms(wall_start, wall_end))


def process_batch(
    hdr_batch: torch.Tensor,
    model: YOLO,
    *,
    profile: bool = False,
    previews: bool = False,
) -> PipelineResult:
    """Run the full HDR preprocessing graph on one batch.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W) on ``model``'s device.
        model: YOLO dark-region segmenter on the same device.
        profile: Record per-stage CUDA events. Ignored off CUDA.
        previews: Also return the display-only CLAHE image and the dark mask.

    Returns:
        result: See :class:`PipelineResult`. The fused image is identical
        whichever flags are set.
    """
    if hdr_batch.device.type != "cuda":
        return _process_batch_sequential(hdr_batch, model, previews)
    return _process_batch_cuda(hdr_batch, model, profile=profile, previews=previews)


def process_batch_gpu(hdr_batch: torch.Tensor, model: YOLO) -> torch.Tensor:
    """Return only the fused LDR batch. See :func:`process_batch`."""
    return process_batch(hdr_batch, model).fused


def process_batch_profiled(
    hdr_batch: torch.Tensor,
    model: YOLO,
) -> tuple[torch.Tensor, dict[str, float], float]:
    """Run the CUDA graph and return per-stage times plus wall-clock time.

    Stage times can overlap. Wall-clock time is the number to compare with the
    30 ms budget.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W) on CUDA.
        model: YOLO dark-region segmenter on the same device.

    Returns:
        fused_ldr: Reinhard-mapped LDR RGB tensor.
        stages: Stage name to milliseconds.
        wall_ms: End-to-end GPU wall-clock time in milliseconds.

    Raises:
        RuntimeError: The batch is not on a CUDA device.
    """
    if hdr_batch.device.type != "cuda":
        raise RuntimeError("process_batch_profiled 需要 CUDA，才能用 CUDA Event 計時。")
    result = process_batch(hdr_batch, model, profile=True)
    return result.fused, result.stages, float(result.wall_ms or 0.0)


def process_batch_show(
    hdr_batch: torch.Tensor,
    model: YOLO,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the same fusion as :func:`process_batch_gpu` and keep two display images.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W) on ``model``'s device.
        model: YOLO dark-region segmenter on the same device.

    Returns:
        fused_ldr: Reinhard-mapped LDR RGB tensor of shape (N, 3, H, W).
        clahe_vis: Display-only tone-mapped CLAHE branch, same shape.
        dark_mask: Mask of shape (N, 1, H, W). ``1`` is low light, ``0`` is bright.
    """
    result = process_batch(hdr_batch, model, previews=True)
    return result.fused, result.clahe, result.mask
