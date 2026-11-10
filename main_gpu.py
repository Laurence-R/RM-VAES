"""GPU preprocessing pipeline for HDR-LDR hybrid visual assistance.

Images are handled in chunks of 32: load, upload, run the GPU pipeline,
download and write, then free that chunk before the next one.
"""

from __future__ import annotations

import glob
import json
import os
import threading
import time
from pathlib import Path

import cv2
import kornia as K
import numpy as np
import torch
import torch.nn.functional as F
from kornia.io import ImageLoadType
from tqdm import tqdm
from ultralytics import YOLO

from tonemap_gpu import linear_tm_gpu, reinhard_tm_gpu

CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (16, 16)
MASK_BLUR_SIGMA = 7.0
YOLO_WEIGHTS = "yolo26n-sem-dark.pt"
SEGMENTER_IMGSZ = 640
SEGMENTER_STRIDE = 32
CHUNK_SIZE = 32
_ENGINE_CACHE: dict[str, "_SegmenterEngine"] = {}


def get_device() -> torch.device:
    """Detect the best available accelerator.

    Returns:
        device: CUDA, MPS, or CPU device.
    """
    if torch.cuda.is_available():
        print("偵測到 NVIDIA GPU (CUDA)，將使用 CUDA 進行加速。")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        print("偵測到 Apple Silicon (MPS)，將使用 Mac GPU 進行加速。")
        return torch.device("mps")
    print("警告：未偵測到 GPU 加速環境，將退回使用 CPU。")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Wait until queued device kernels finish.

    Args:
        device: Target torch device.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def get_image_paths(folder_path: str, extension: str = "*.png") -> list[str]:
    """List image paths in a folder.

    Args:
        folder_path: Directory that contains input images.
        extension: Glob pattern for file names. Default ``*.png``.

    Returns:
        image_paths: Absolute paths, empty if the folder is missing.
    """
    if not os.path.exists(folder_path):
        print(f"錯誤：找不到資料夾 '{folder_path}'。")
        return []
    search_pattern = os.path.join(folder_path, extension)
    return [os.path.abspath(path) for path in glob.glob(search_pattern)]


def load_hdr_image(path: str) -> torch.Tensor | None:
    """Load one HDR image to CPU as RGB float32 in [0, 1], CHW layout.

    Args:
        path: Image file path.

    Returns:
        hdr: CPU tensor of shape (3, H, W), or ``None`` if loading fails.
    """
    try:
        img = K.io.load_image(path, ImageLoadType.UNCHANGED, device="cpu")
    except Exception as exc:
        print(f"無法讀取影像: {path} ({exc})")
        return None

    if img.shape[0] == 4:
        img = img[:3]

    if img.dtype == torch.uint16:
        hdr = img.float() / 65535.0
    elif img.dtype == torch.uint8:
        hdr = img.float() / 255.0
    elif img.dtype.is_floating_point:
        hdr = img.float()
    else:
        print(f"不支援的影像型態 {img.dtype}: {path}")
        return None

    return hdr.contiguous()


def load_all_hdr_images(image_paths: list[str]) -> tuple[list[torch.Tensor], list[str]]:
    """Read every image from disk into CPU memory.

    Args:
        image_paths: Paths to load.

    Returns:
        cpu_images: CPU float32 CHW tensors in [0, 1].
        valid_paths: Paths that loaded successfully, aligned with ``cpu_images``.
    """
    cpu_images: list[torch.Tensor] = []
    valid_paths: list[str] = []
    for path in tqdm(image_paths, desc="載入影像"):
        hdr = load_hdr_image(path)
        if hdr is None:
            continue
        if hdr.device.type == "cpu" and torch.cuda.is_available():
            hdr = hdr.pin_memory()
        cpu_images.append(hdr)
        valid_paths.append(path)
    return cpu_images, valid_paths


def upload_to_gpu(cpu_images: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    """Upload a preloaded CPU batch to the compute device.

    Args:
        cpu_images: CPU tensors from :func:`load_all_hdr_images`.
        device: Destination device.

    Returns:
        gpu_images: The same tensors on ``device``.
    """
    gpu_images = [
        img.to(device, non_blocking=True) for img in tqdm(cpu_images, desc="上傳至 GPU")
    ]
    synchronize(device)
    return gpu_images


def stack_same_size(gpu_images: list[torch.Tensor]) -> torch.Tensor | None:
    """Stack GPU images when they share one CHW shape.

    Args:
        gpu_images: Per-image GPU tensors of shape (C, H, W).

    Returns:
        batch: Tensor of shape (N, C, H, W), or ``None`` if shapes differ.
    """
    shapes = {tuple(img.shape) for img in gpu_images}
    if len(shapes) != 1:
        return None
    return torch.stack(gpu_images, dim=0)


def apply_clahe_gpu(
    hdr: torch.Tensor,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    grid_size: tuple[int, int] = CLAHE_GRID_SIZE,
) -> torch.Tensor:
    """Apply CLAHE on the Y channel of an HDR batch, staying on GPU.

    Args:
        hdr: HDR RGB tensor of shape (N, 3, H, W), float32 in [0, 1].
        clip_limit: CLAHE contrast clip limit. Default 2.0.
        grid_size: Tile grid ``(GH, GW)``. Default (16, 16).

    Returns:
        enhanced: CLAHE-enhanced HDR RGB tensor of the same shape, still on GPU.
    """
    hdr = hdr.clamp(0.0, 1.0)
    ycbcr = K.color.rgb_to_ycbcr(hdr)
    y_channel = ycbcr[:, :1]
    cbcr_channels = ycbcr[:, 1:]
    y_enhanced = K.enhance.equalize_clahe(
        y_channel,
        clip_limit=float(clip_limit),
        grid_size=grid_size,
    )
    enhanced = K.color.ycbcr_to_rgb(torch.cat([y_enhanced, cbcr_channels], dim=1))
    return enhanced.clamp(0.0, 1.0)


def gaussian_kernel_size(sigma: float) -> int:
    """Choose an odd kernel size matching OpenCV ``ksize=(0, 0)`` for 32-bit images.

    Args:
        sigma: Gaussian standard deviation.

    Returns:
        kernel_size: Positive odd integer.
    """
    k = int(round(sigma * 8.0 + 1.0))
    if k % 2 == 0:
        k += 1
    return max(k, 3)


def blur_dark_mask_gpu(dark_mask: torch.Tensor, sigma: float = MASK_BLUR_SIGMA) -> torch.Tensor:
    """Smooth a low-light mask with Kornia's separable 2D Gaussian blur.

    Args:
        dark_mask: Binary or soft mask of shape (N, 1, H, W) on GPU.
        sigma: Gaussian standard deviation. Default 7.0.

    Returns:
        weight_map: Blurred fusion weights of the same shape, values in [0, 1].
    """
    ksize = gaussian_kernel_size(sigma)
    weight_map = K.filters.gaussian_blur2d(
        dark_mask,
        kernel_size=(ksize, ksize),
        sigma=(sigma, sigma),
        border_type="reflect",
        separable=True,
    )
    return weight_map.clamp(0.0, 1.0)


def fuse_hdr_gpu(
    clahe_hdr: torch.Tensor,
    original_hdr: torch.Tensor,
    weight_map: torch.Tensor,
) -> torch.Tensor:
    """Blend CLAHE HDR and original HDR with a low-light weight map.

    Dark regions (weight near 1) take the CLAHE image; bright regions keep the
    original. Both inputs remain HDR; the result is still HDR.

    Args:
        clahe_hdr: CLAHE-enhanced HDR, shape (N, 3, H, W).
        original_hdr: Original HDR, shape (N, 3, H, W).
        weight_map: Blurred dark mask, shape (N, 1, H, W).

    Returns:
        fused_hdr: Fused HDR tensor of shape (N, 3, H, W) on GPU.
    """
    return clahe_hdr * weight_map + original_hdr * (1.0 - weight_map)


def resolve_dark_class_id(model: YOLO) -> int:
    """Find the semantic class id that represents dark regions.

    Args:
        model: Loaded YOLO semantic-segmentation model.

    Returns:
        class_id: Index of the ``dark`` class, or 1 if the name is missing.
    """
    for class_id, name in model.names.items():
        if str(name).lower() == "dark":
            return int(class_id)
    return 1


def _letterbox_one(image: torch.Tensor, imgsz: int = SEGMENTER_IMGSZ) -> torch.Tensor:
    """Letterbox one RGB CHW image the way ``YOLO.predict`` does.

    ``predict`` defaults to ``rect=True``, so the network input is the minimum
    stride-aligned rectangle, not a square 640. OpenCV does the resize because
    that is the interpolation the reference mask was measured with. The download
    uses a non-blocking copy and waits on the current stream only, so the CLAHE
    stream is left free. A blocking ``.cpu()`` would wait for every stream.

    Args:
        image: RGB float tensor of shape (3, H, W), values in [0, 1].
        imgsz: Long-side target before stride padding. Default 640.

    Returns:
        letterboxed: RGB float tensor of shape (1, 3, H', W') on the same device.
    """
    from ultralytics.data.augment import LetterBox

    u8 = image.clamp(0.0, 1.0).mul(255.0).to(torch.uint8)
    bgr = u8[[2, 1, 0]].permute(1, 2, 0).contiguous()
    host = torch.empty(bgr.shape, dtype=torch.uint8, pin_memory=True)
    host.copy_(bgr, non_blocking=True)
    torch.cuda.current_stream(bgr.device).synchronize()
    letter = LetterBox((imgsz, imgsz), auto=True, stride=SEGMENTER_STRIDE)(image=host.numpy())
    rgb = torch.from_numpy(np.ascontiguousarray(letter[:, :, ::-1]))
    rgb = rgb.permute(2, 0, 1).unsqueeze(0)
    return rgb.to(device=image.device, dtype=torch.float32, non_blocking=True).div_(255.0)


def _torch_dtype(trt_dtype: object, trt: object) -> torch.dtype:
    """Map a TensorRT data type to a torch dtype.

    Args:
        trt_dtype: ``tensorrt.DataType`` value from the engine.
        trt: Imported TensorRT module.

    Returns:
        dtype: Matching torch dtype.

    Raises:
        RuntimeError: The engine uses a dtype this pipeline does not bind.
    """
    table = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.UINT8: torch.uint8,
        trt.DataType.BOOL: torch.bool,
    }
    if hasattr(trt.DataType, "INT64"):
        table[trt.DataType.INT64] = torch.int64
    if hasattr(trt.DataType, "INT8"):
        table[trt.DataType.INT8] = torch.int8
    dtype = table.get(trt_dtype)
    if dtype is None:
        raise RuntimeError(f"不支援的 TensorRT dtype：{trt_dtype}")
    return dtype


def _read_engine_header(path: Path) -> tuple[int, dict]:
    """Read the Ultralytics length-prefixed JSON header in front of an engine.

    Args:
        path: ``.engine`` file written by Ultralytics export.

    Returns:
        header: Byte offset of the serialized engine and the metadata dict.
            Metadata is empty when the file has no header.
    """
    with path.open("rb") as handle:
        length = int.from_bytes(handle.read(4), byteorder="little")
        file_size = handle.seek(0, os.SEEK_END)
        if 0 < length <= file_size - 4:
            handle.seek(4)
            try:
                return 4 + length, json.loads(handle.read(length))
            except json.JSONDecodeError:
                return 0, {}
    return 0, {}


class _SegmenterEngine:
    """One static FP16 TensorRT engine bound to persistent GPU buffers.

    Inference is ``execute_async_v3`` on the caller's current CUDA stream.
    The context is not synchronized, so a CLAHE stream can run at the same time.
    """

    def __init__(self, path: Path, device: torch.device) -> None:
        """Deserialize ``path`` and allocate its input and output buffers.

        Args:
            path: Ultralytics ``.engine`` file for this GPU.
            device: CUDA device that will own the buffers.

        Raises:
            RuntimeError: TensorRT is missing, or the engine does not expose one input and one output.
        """
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError(
                "未安裝 TensorRT。請先執行 uv sync，再執行 uv run python export_sem_engine.py"
            ) from exc

        logger = trt.Logger(trt.Logger.ERROR)
        offset, _metadata = _read_engine_header(path)
        with path.open("rb") as handle, torch.cuda.device(device):
            handle.seek(offset)
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(handle.read())
        if engine is None:
            raise RuntimeError(f"無法載入 TensorRT engine：{path}")

        context = engine.create_execution_context()
        self.runtime = runtime
        self.engine = engine
        input_name = None
        output_name = None
        input_dtype = None
        output_dtype = None
        input_shape = None
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            if is_input:
                input_name = name
                input_dtype = _torch_dtype(engine.get_tensor_dtype(name), trt)
                input_shape = tuple(engine.get_tensor_shape(name))
            elif output_name is None:
                output_name = name
                output_dtype = _torch_dtype(engine.get_tensor_dtype(name), trt)
            else:
                raise RuntimeError(f"{path} 有多於一個輸出（{output_name}, {name}）。")

        if input_name is None or output_name is None or input_shape is None:
            raise RuntimeError(f"{path} 缺少輸入或輸出 binding。")

        dynamic = any(dim < 0 for dim in input_shape)
        if dynamic:
            input_shape = tuple(engine.get_tensor_profile_shape(input_name, 0)[1])
            if not context.set_input_shape(input_name, input_shape):
                raise RuntimeError(f"{path} 無法設定最佳輸入形狀 {input_shape}。")
        output_shape = tuple(context.get_tensor_shape(output_name))
        if any(dim < 0 for dim in output_shape):
            raise RuntimeError(f"{path} 的輸出形狀仍是動態的：{output_shape}。")

        self.context = context
        self.dynamic = dynamic
        self.input_name = input_name
        self.output_name = output_name
        self.input = torch.empty(input_shape, dtype=input_dtype, device=device)
        self.output = torch.empty(output_shape, dtype=output_dtype, device=device)

    def infer(self, image: torch.Tensor) -> torch.Tensor:
        """Enqueue one letterboxed image on the current CUDA stream.

        Args:
            image: RGB tensor of shape (1, 3, H, W), values in [0, 1]. H and W follow the
                rectangular letterbox and must sit inside the engine profile.

        Returns:
            output: Engine output buffer. Valid on this stream until the next ``infer`` call.

        Raises:
            RuntimeError: The image shape does not match the engine, or enqueue fails.
        """
        if image.dtype != self.input.dtype:
            image = image.to(dtype=self.input.dtype)
        if tuple(image.shape) != tuple(self.input.shape):
            if not self.dynamic or not self.context.set_input_shape(self.input_name, tuple(image.shape)):
                raise RuntimeError(f"engine 輸入形狀 {tuple(self.input.shape)}，收到 {tuple(image.shape)}。")
            out_shape = tuple(self.context.get_tensor_shape(self.output_name))
            self.input = torch.empty(tuple(image.shape), dtype=self.input.dtype, device=self.input.device)
            self.output = torch.empty(out_shape, dtype=self.output.dtype, device=self.output.device)
        self.input.copy_(image)
        self.context.set_tensor_address(self.input_name, int(self.input.data_ptr()))
        self.context.set_tensor_address(self.output_name, int(self.output.data_ptr()))
        stream = torch.cuda.current_stream(self.input.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 失敗。")
        return self.output


def _engine_path(model: YOLO) -> Path:
    """Return the ``.engine`` file that sits beside the loaded ``.pt`` weights.

    Args:
        model: Ultralytics YOLO handle whose ``ckpt_path`` names the PyTorch weights.

    Returns:
        path: Sibling engine path. The file is not required to exist yet.
    """
    weights = Path(model.ckpt_path or YOLO_WEIGHTS)
    return weights.with_suffix(".engine")


def _engine_for(model: YOLO, device: torch.device) -> _SegmenterEngine:
    """Load and cache the segmenter engine for ``model``.

    Args:
        model: YOLO semantic model. Only its checkpoint path and class names are used.
        device: CUDA device for the bindings.

    Returns:
        engine: Cached runner.

    Raises:
        FileNotFoundError: The engine has not been exported on this GPU.
    """
    path = _engine_path(model)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 TensorRT engine：{path}。請先執行：uv run python export_sem_engine.py"
        )
    key = str(path.resolve())
    engine = _ENGINE_CACHE.get(key)
    if engine is None:
        engine = _SegmenterEngine(path, device)
        _ENGINE_CACHE[key] = engine
    return engine


def _dark_mask_from_output(
    output: torch.Tensor,
    orig_hw: tuple[int, int],
    dark_class_id: int,
    letter_hw: tuple[int, int],
) -> torch.Tensor:
    """Turn one engine output into a full-resolution dark mask.

    The exported engine returns logits at the letterboxed resolution. Those are
    restored with bilinear sampling, letterbox padding is removed, and only
    then reduced with ``argmax``, matching Ultralytics ``predict()``. A baked
    class map, if one is ever loaded, is resized with nearest neighbors.

    Args:
        output: Engine output for one image, still on the inference stream.
        orig_hw: Original ``(height, width)`` before letterbox.
        dark_class_id: Semantic id of the dark class.
        letter_hw: Letterboxed ``(height, width)`` the engine consumed.

    Returns:
        mask: Float tensor of shape (H, W), 1 = dark, 0 = bright.
    """
    from ultralytics.utils import ops

    pred = output
    if pred.ndim == 2:
        pred = pred.unsqueeze(0).unsqueeze(0)
    elif pred.ndim == 3:
        pred = pred.unsqueeze(1)

    if pred.shape[1] == 1:
        if pred.shape[-2:] != letter_hw:
            pred = F.interpolate(pred.float(), size=letter_hw, mode="nearest")
        else:
            pred = pred.float()
        class_map = ops.scale_masks(pred, orig_hw, mode="nearest")[0, 0]
    else:
        pred = pred.float()
        if pred.shape[-2:] != letter_hw:
            pred = F.interpolate(pred, size=letter_hw, mode="bilinear", align_corners=False)
        class_map = ops.scale_masks(pred, orig_hw)[0].argmax(0)
    return (class_map == dark_class_id).to(dtype=torch.float32)


def extract_dark_masks(ldr_images: torch.Tensor, model: YOLO) -> torch.Tensor:
    """Run the FP16 segmenter on Linear-TM LDR images and return GPU dark masks.

    The rectangular letterbox matches ``predict(rect=True)`` and is the only
    host copy. It waits on the caller's CUDA stream, not the whole device, and
    Ultralytics ``predict()`` is not used.

    Args:
        ldr_images: Linear-TM LDR RGB tensor of shape (N, 3, H, W), float32 [0, 1], GPU.
        model: YOLO semantic model. Its checkpoint path selects the engine and its
            names select the dark class.

    Returns:
        dark_masks: Float mask of shape (N, 1, H, W) on GPU, 1 = dark, 0 = bright.

    Raises:
        RuntimeError: ``ldr_images`` is not on CUDA.
        FileNotFoundError: The matching ``.engine`` file is missing.
    """
    if ldr_images.device.type != "cuda":
        raise RuntimeError("extract_dark_masks 需要 CUDA 上的 TensorRT engine。")

    engine = _engine_for(model, ldr_images.device)
    dark_class_id = resolve_dark_class_id(model)
    height, width = int(ldr_images.shape[-2]), int(ldr_images.shape[-1])
    masks = []
    for index in range(ldr_images.shape[0]):
        letter = _letterbox_one(ldr_images[index])
        output = engine.infer(letter)
        masks.append(
            _dark_mask_from_output(output, (height, width), dark_class_id, tuple(letter.shape[-2:]))
        )
    return torch.stack(masks, dim=0).unsqueeze(1)


_BRANCH_STREAMS: dict[str, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}
_MASK_POOLS: dict[str, torch.cuda.MemPool] = {}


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


def _process_batch_sequential(
    hdr_batch: torch.Tensor,
    model: YOLO,
    previews: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the preprocessing graph on one stream.

    CUDA uses this only as the numerical reference. The live path overlaps
    CLAHE with the dark-mask branch. Display previews are computed after fusion
    and are not fed back into it.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W).
        model: YOLO dark-region segmenter on the same device.
        previews: Also return a display-only CLAHE image and the blurred mask.

    Returns:
        fused_ldr: Reinhard-mapped LDR RGB tensor of shape (N, 3, H, W).
        When ``previews`` is true, also the tone-mapped CLAHE branch and the
        weight map, neither of which replaces ``fused_ldr``.
    """
    ldr_for_yolo = linear_tm_gpu(hdr_batch, gamma=1.0)
    dark_mask = extract_dark_masks(ldr_for_yolo, model)
    weight_map = blur_dark_mask_gpu(dark_mask, sigma=MASK_BLUR_SIGMA)
    clahe_hdr = apply_clahe_gpu(hdr_batch)
    fused_hdr = fuse_hdr_gpu(clahe_hdr, hdr_batch, weight_map)
    fused_ldr = reinhard_tm_gpu(fused_hdr, gamma=1.0)
    if not previews:
        return fused_ldr
    clahe_vis = reinhard_tm_gpu(clahe_hdr, gamma=1.0)
    return fused_ldr, clahe_vis, dark_mask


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


def _process_batch_cuda(
    hdr_batch: torch.Tensor,
    model: YOLO,
    profile: bool,
    previews: bool = False,
) -> tuple[torch.Tensor, dict[str, float] | None, float | None, tuple[torch.Tensor, torch.Tensor] | None]:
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

    Returns:
        fused_ldr: Reinhard-mapped LDR RGB tensor on the caller's stream.
        stages: Stage name to milliseconds, or ``None`` when not profiling.
        wall_ms: Wall-clock milliseconds of the whole graph, or ``None``.
        shown: Display-only CLAHE image and blurred mask, or ``None``.
            These are produced after the fused image and are not part of the timed graph.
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
    shown = None
    if previews:
        clahe_vis = reinhard_tm_gpu(clahe_hdr, gamma=1.0)
        shown = (clahe_vis, dark_mask)

    if not profile:
        return fused_ldr, None, None, shown
    wall_end.synchronize()
    stages = {
        "Linear TM": _elapsed_ms(linear_start, linear_end),
        "YOLO26-SEM-DARK": _elapsed_ms(yolo_start, yolo_end),
        "CLAHE": _elapsed_ms(clahe_start, clahe_end),
        "Gaussian Blur": _elapsed_ms(blur_start, blur_end),
        "Fusion": _elapsed_ms(fuse_start, fuse_end),
        "Reinhard TM": _elapsed_ms(reinhard_start, reinhard_end),
    }
    return fused_ldr, stages, _elapsed_ms(wall_start, wall_end), shown


def process_batch_gpu(hdr_batch: torch.Tensor, model: YOLO) -> torch.Tensor:
    """Run the full HDR preprocessing graph on one batch.

    On CUDA, CLAHE and the dark-mask branch run on two streams. The fused
    image matches the single-stream graph.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W) on ``model``'s device.
        model: YOLO dark-region segmenter on the same device.

    Returns:
        fused_ldr: Reinhard-mapped LDR RGB tensor of shape (N, 3, H, W).
    """
    if hdr_batch.device.type != "cuda":
        fused_ldr = _process_batch_sequential(hdr_batch, model)
        return fused_ldr
    fused_ldr, _stages, _wall_ms, _shown = _process_batch_cuda(hdr_batch, model, profile=False)
    return fused_ldr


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
    fused_ldr, stages, wall_ms, _shown = _process_batch_cuda(hdr_batch, model, profile=True)
    return fused_ldr, stages or {}, float(wall_ms or 0.0)


def process_batch_show(
    hdr_batch: torch.Tensor,
    model: YOLO,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the same fusion as :func:`process_batch_gpu` and keep two display images.

    The returned CLAHE image is tone-mapped only so it can be shown. Fusion still
    reads the original CLAHE HDR tensor and the blurred weight. The returned mask
    is the boolean dark mask, kept for display and not used in fusion.

    Args:
        hdr_batch: Original HDR RGB tensor of shape (N, 3, H, W) on ``model``'s device.
        model: YOLO dark-region segmenter on the same device.

    Returns:
        fused_ldr: Reinhard-mapped LDR RGB tensor of shape (N, 3, H, W).
        clahe_vis: Display-only tone-mapped CLAHE branch, same shape.
        dark_mask: Boolean mask of shape (N, 1, H, W). ``1`` is low light, ``0`` is bright.
    """
    if hdr_batch.device.type != "cuda":
        shown = _process_batch_sequential(hdr_batch, model, previews=True)
        fused_ldr, clahe_vis, weight_map = shown  # type: ignore[misc]
        return fused_ldr, clahe_vis, weight_map
    fused_ldr, _stages, _wall_ms, shown = _process_batch_cuda(
        hdr_batch,
        model,
        profile=False,
        previews=True,
    )
    clahe_vis, weight_map = shown or (fused_ldr, fused_ldr[:, :1])
    return fused_ldr, clahe_vis, weight_map


def run_gpu_pipeline(
    gpu_images: list[torch.Tensor],
    model: YOLO,
) -> list[torch.Tensor]:
    """Process every GPU-resident HDR image.

    Same-size images are stacked so CLAHE, blur, fusion, and Reinhard run as
    one batch. Mixed sizes stay on GPU and are processed sequentially.

    Args:
        gpu_images: HDR tensors of shape (3, H, W) already on GPU.
        model: YOLO model on the same device.

    Returns:
        gpu_ldr_images: Fused LDR tensors of shape (3, H, W) still on GPU.
    """
    batch = stack_same_size(gpu_images)
    if batch is not None:
        fused = process_batch_gpu(batch, model)
        return list(fused.unbind(dim=0))

    outputs: list[torch.Tensor] = []
    for hdr in tqdm(gpu_images, desc="GPU 前處理"):
        outputs.append(process_batch_gpu(hdr.unsqueeze(0), model)[0])
    return outputs


def iter_chunks(items: list, size: int = CHUNK_SIZE) -> list[list]:
    """Split a sequence into consecutive chunks.

    Args:
        items: Sequence to split.
        size: Maximum number of items in one chunk. Default 32.

    Returns:
        chunks: Lists of at most ``size`` items, in the original order.
    """
    return [items[start:start + size] for start in range(0, len(items), size)]


def release_gpu_memory() -> None:
    """Return cached CUDA blocks so the next chunk can allocate them."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def process_image_chunk(
    image_paths: list[str],
    model: YOLO,
    device: torch.device,
    output_folder: str,
) -> int:
    """Load, process, and save one chunk, then free its tensors.

    Args:
        image_paths: Paths for this chunk.
        model: YOLO model already on ``device``.
        device: Compute device.
        output_folder: Directory for PNG outputs.

    Returns:
        count: Number of images written.
    """
    cpu_images, valid_paths = load_all_hdr_images(image_paths)
    if not cpu_images:
        return 0

    gpu_images = upload_to_gpu(cpu_images, device)
    del cpu_images
    gpu_ldr_images = run_gpu_pipeline(gpu_images, model)
    del gpu_images
    save_ldr_images(gpu_ldr_images, valid_paths, output_folder)
    count = len(valid_paths)
    del gpu_ldr_images
    release_gpu_memory()
    return count


def save_ldr_images(
    gpu_ldr_images: list[torch.Tensor],
    valid_paths: list[str],
    output_folder: str,
) -> None:
    """Download fused LDR images once, then write them with OpenCV on CPU.

    Args:
        gpu_ldr_images: GPU RGB tensors of shape (3, H, W), float32 in [0, 1].
        valid_paths: Original paths, same order as ``gpu_ldr_images``.
        output_folder: Directory for PNG outputs.
    """
    os.makedirs(output_folder, exist_ok=True)

    batch = stack_same_size(gpu_ldr_images)
    if batch is not None:
        ldr_u8 = batch.clamp(0.0, 1.0).mul(255.0).to(torch.uint8)
        ldr_bgr = ldr_u8[:, [2, 1, 0]].permute(0, 2, 3, 1).contiguous().cpu().numpy()
        for i, src_path in enumerate(tqdm(valid_paths, desc="寫入影像")):
            save_path = os.path.join(output_folder, os.path.basename(src_path))
            cv2.imwrite(save_path, ldr_bgr[i])
        return

    for gpu_img, src_path in tqdm(
        list(zip(gpu_ldr_images, valid_paths)),
        desc="寫入影像",
    ):
        ldr_u8 = gpu_img.clamp(0.0, 1.0).mul(255.0).to(torch.uint8)
        ldr_bgr = ldr_u8[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()
        save_path = os.path.join(output_folder, os.path.basename(src_path))
        cv2.imwrite(save_path, ldr_bgr)


def main() -> None:
    """Process the folder in chunks of 32: load, GPU pipeline, save, release."""
    input_folder = "./input-images"
    output_folder = "./output-images-ours-rl"
    os.makedirs(output_folder, exist_ok=True)

    device = get_device()
    image_paths = get_image_paths(input_folder, "*.png")
    if not image_paths:
        print(f"在 {input_folder} 中找不到任何影像。")
        return

    chunks = iter_chunks(image_paths, CHUNK_SIZE)
    print(f"\n找到 {len(image_paths)} 張影像，每 {CHUNK_SIZE} 張一輪載入、處理、寫出。")

    print(f"載入 {YOLO_WEIGHTS}...")
    model = YOLO(YOLO_WEIGHTS)
    model.to(device)

    written = 0
    start_time = time.time()
    for index, chunk in enumerate(chunks, start=1):
        print(f"\n第 {index}/{len(chunks)} 輪（{len(chunk)} 張）")
        written += process_image_chunk(chunk, model, device, output_folder)
    elapsed = time.time() - start_time
    print(f"\n已處理 {written} 張影像，輸出至 {output_folder}，耗時 {elapsed:.1f} 秒。")


if __name__ == "__main__":
    main()
