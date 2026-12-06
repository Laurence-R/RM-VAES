"""Dark-region segmentation through an FP16 TensorRT engine.

The high-bit-depth pipeline uses :func:`extract_dark_weights` (float letterbox,
soft weights). :func:`extract_dark_masks` is the IMP2026 path: 8-bit
letterbox and a hard mask, kept for the ``l-r`` baseline.

The ``.pt`` weights are only used for their class names and to locate the
sibling ``.engine`` file. Build that engine once per GPU with
``uv run python scripts/export_engine.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from rmvaes.config import SEGMENTER_IMGSZ, SEGMENTER_STRIDE
from rmvaes.paths import SEGMENTER_WEIGHTS

_ENGINE_CACHE: dict[str, _SegmenterEngine] = {}


def load_segmenter(weights: str | Path = SEGMENTER_WEIGHTS) -> YOLO:
    """Load the dark-region segmenter handle.

    Args:
        weights: ``.pt`` checkpoint. Default ``weights/yolo26n-sem-dark.pt``.

    Returns:
        model: Ultralytics handle. Move it with ``model.to(device)`` before use.
    """
    return YOLO(str(weights))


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


LETTERBOX_PAD = 114 / 255
"""Ultralytics pads letterboxed images with 114 on the 0-255 scale, scaled to the image's range."""


def letterbox_geometry(height: int, width: int, imgsz: int = SEGMENTER_IMGSZ) -> tuple[int, int, int, int, int, int]:
    """Where ``LetterBox(auto=True, center=True)`` puts an image, as Ultralytics computes it.

    Args:
        height: Input height.
        width: Input width.
        imgsz: Long-side target before stride padding.

    Returns:
        geometry: ``(new_h, new_w, top, bottom, left, right)``: the resized size
            and the padding on each side.
    """
    ratio = min(imgsz / height, imgsz / width)
    new_w, new_h = max(round(width * ratio), 1), max(round(height * ratio), 1)
    dw = (imgsz - new_w) % SEGMENTER_STRIDE / 2
    dh = (imgsz - new_h) % SEGMENTER_STRIDE / 2
    return new_h, new_w, round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)


def letterbox_gpu(images: torch.Tensor, imgsz: int = SEGMENTER_IMGSZ) -> torch.Tensor:
    """Letterbox a float batch on its own device, without rounding to 8 bits.

    Same geometry as Ultralytics' ``LetterBox``; the bilinear resize without
    antialiasing matches OpenCV's ``INTER_LINEAR`` on float images. Used for the
    high-bit-depth segmenter, which was trained on 16-bit inputs; the 8-bit
    :func:`_letterbox_one` stays for the old model.

    Args:
        images: Shape ``(N, 3, H, W)``, values in ``[0, 1]``.
        imgsz: Long-side target before stride padding.

    Returns:
        letterboxed: Shape ``(N, 3, H', W')``, float32.
    """
    new_h, new_w, top, bottom, left, right = letterbox_geometry(images.shape[-2], images.shape[-1], imgsz)
    x = images.float()
    if (new_h, new_w) != tuple(x.shape[-2:]):
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return F.pad(x, (left, right, top, bottom), value=LETTERBOX_PAD)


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
    """One FP16 TensorRT engine bound to persistent GPU buffers.

    Inference is ``execute_async_v3`` on the caller's current CUDA stream.
    The context is not synchronized, so a CLAHE stream can run at the same time.
    The dark segmenter has one output; the object protector (#57) has two.
    """

    def __init__(self, path: Path, device: torch.device) -> None:
        """Deserialize ``path`` and allocate its input and output buffers.

        Args:
            path: Ultralytics ``.engine`` file for this GPU.
            device: CUDA device that will own the buffers.

        Raises:
            RuntimeError: TensorRT is missing, or the engine does not expose one input and at least one output.
        """
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError(
                "未安裝 TensorRT。請先執行 uv sync，再執行 uv run python scripts/export_engine.py"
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
        input_dtype = None
        input_shape = None
        output_names: list[str] = []
        output_dtypes: list[torch.dtype] = []
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                input_name = name
                input_dtype = _torch_dtype(engine.get_tensor_dtype(name), trt)
                input_shape = tuple(engine.get_tensor_shape(name))
            else:
                output_names.append(name)
                output_dtypes.append(_torch_dtype(engine.get_tensor_dtype(name), trt))

        if input_name is None or not output_names or input_shape is None:
            raise RuntimeError(f"{path} 缺少輸入或輸出 binding。")

        dynamic = any(dim < 0 for dim in input_shape)
        if dynamic:
            input_shape = tuple(engine.get_tensor_profile_shape(input_name, 0)[1])
            if not context.set_input_shape(input_name, input_shape):
                raise RuntimeError(f"{path} 無法設定最佳輸入形狀 {input_shape}。")

        self.context = context
        self.dynamic = dynamic
        self.input_name = input_name
        self.output_names = output_names
        self.output_dtypes = output_dtypes
        # Buffers must be normal tensors: the engine may be built under
        # inference_mode on one thread and fed from the mask-branch thread,
        # where inference_mode (thread-local) is off and in-place copies into
        # inference tensors are rejected.
        with torch.inference_mode(False):
            self.input = torch.empty(input_shape, dtype=input_dtype, device=device)
        self._allocate_outputs(path)

    def _allocate_outputs(self, path: Path | str = "engine") -> None:
        """Allocate one buffer per output for the current input shape.

        Args:
            path: Engine name for the error message.

        Raises:
            RuntimeError: An output shape is still dynamic.
        """
        outputs = []
        for name, dtype in zip(self.output_names, self.output_dtypes):
            shape = tuple(self.context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError(f"{path} 的輸出形狀仍是動態的：{shape}。")
            with torch.inference_mode(False):
                outputs.append(torch.empty(shape, dtype=dtype, device=self.input.device))
        self.outputs = outputs

    @property
    def output(self) -> torch.Tensor:
        """The first output buffer."""
        return self.outputs[0]

    def infer(self, image: torch.Tensor) -> torch.Tensor:
        """Enqueue one letterboxed image on the current CUDA stream.

        Args:
            image: RGB tensor of shape (1, 3, H, W), values in [0, 1]. H and W follow the
                rectangular letterbox and must sit inside the engine profile.

        Returns:
            output: The first output buffer. Valid on this stream until the next ``infer`` call.

        Raises:
            RuntimeError: The image shape does not match the engine, or enqueue fails.
        """
        return self.infer_all(image)[0]

    def infer_all(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Like :meth:`infer`, returning every output buffer in binding order.

        Args:
            image: RGB tensor of shape (1, 3, H, W), values in [0, 1].

        Returns:
            outputs: The output buffers, valid on this stream until the next call.

        Raises:
            RuntimeError: The image shape does not match the engine, or enqueue fails.
        """
        if image.dtype != self.input.dtype:
            image = image.to(dtype=self.input.dtype)
        if tuple(image.shape) != tuple(self.input.shape):
            if not self.dynamic or not self.context.set_input_shape(self.input_name, tuple(image.shape)):
                raise RuntimeError(f"engine 輸入形狀 {tuple(self.input.shape)}，收到 {tuple(image.shape)}。")
            with torch.inference_mode(False):
                self.input = torch.empty(tuple(image.shape), dtype=self.input.dtype, device=self.input.device)
            self._allocate_outputs()
        self.input.copy_(image)
        self.context.set_tensor_address(self.input_name, int(self.input.data_ptr()))
        for name, buffer in zip(self.output_names, self.outputs):
            self.context.set_tensor_address(name, int(buffer.data_ptr()))
        stream = torch.cuda.current_stream(self.input.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 失敗。")
        return self.outputs


def engine_path(model: YOLO) -> Path:
    """Return the ``.engine`` file that sits beside the loaded ``.pt`` weights.

    Args:
        model: Ultralytics YOLO handle whose ``ckpt_path`` names the PyTorch weights.

    Returns:
        path: Sibling engine path. The file is not required to exist yet.
    """
    weights = Path(model.ckpt_path or SEGMENTER_WEIGHTS)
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
    return _engine_at(engine_path(model), device)


def _engine_at(path: Path, device: torch.device, export_hint: str = "") -> _SegmenterEngine:
    """Load and cache the engine stored at ``path``.

    Args:
        path: ``.engine`` file.
        device: CUDA device for the bindings.
        export_hint: Extra arguments of ``scripts/export_engine.py`` shown in the error.

    Returns:
        engine: Cached runner.

    Raises:
        FileNotFoundError: The engine has not been exported on this GPU.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 TensorRT engine：{path}。請先執行：uv run python scripts/export_engine.py{export_hint}"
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


def dark_weights_from_logits(
    logits: torch.Tensor, orig_hw: tuple[int, int], dark_class_id: int, imgsz: int = SEGMENTER_IMGSZ
) -> torch.Tensor:
    """Turn letterboxed logits into a full-resolution dark-region weight in ``[0, 1]``.

    The padding is cut off, the logits are restored to the input size by
    bilinear interpolation, and the dark-class softmax probability is the
    weight. With two classes the weight is above 0.5 exactly where ``argmax``
    would call the pixel dark, so the hard mask is the weight thresholded at
    0.5; in between, the interpolated logits give a soft edge.

    Args:
        logits: Shape ``(N, C, h, w)`` at the letterboxed resolution, or smaller.
        orig_hw: ``(H, W)`` of the image before letterboxing.
        dark_class_id: Index of the dark class.
        imgsz: Letterbox target the logits came from.

    Returns:
        weights: Shape ``(N, 1, H, W)``, float32.
    """
    new_h, new_w, top, bottom, left, right = letterbox_geometry(*orig_hw, imgsz)
    letter_hw = (new_h + top + bottom, new_w + left + right)
    x = logits.float()
    if tuple(x.shape[-2:]) != letter_hw:
        x = F.interpolate(x, size=letter_hw, mode="bilinear", align_corners=False)
    x = x[..., top : top + new_h, left : left + new_w]
    x = F.interpolate(x, size=orig_hw, mode="bilinear", align_corners=False)
    return x.softmax(dim=1)[:, dark_class_id : dark_class_id + 1]


def extract_dark_weights(images: torch.Tensor, model: YOLO) -> torch.Tensor:
    """Run the high-bit-depth segmenter and return soft dark-region weights.

    Everything stays on the caller's CUDA stream: the float letterbox, the
    TensorRT engine and :func:`dark_weights_from_logits`. Nothing is copied to
    the host, so this does not block the calling thread.

    Args:
        images: BT.709-encoded RGB, shape ``(N, 3, H, W)``, float in ``[0, 1]``, on CUDA;
            the encoding the segmenter was trained on.
        model: YOLO semantic model. Its checkpoint path selects the engine and its
            names select the dark class.

    Returns:
        weights: Shape ``(N, 1, H, W)`` on the same device, 1 = dark.

    Raises:
        RuntimeError: ``images`` is not on CUDA.
        FileNotFoundError: The matching ``.engine`` file is missing.
    """
    if images.device.type != "cuda":
        raise RuntimeError("extract_dark_weights 需要 CUDA 上的 TensorRT engine。")
    engine = _engine_for(model, images.device)
    dark_class_id = resolve_dark_class_id(model)
    orig_hw = (int(images.shape[-2]), int(images.shape[-1]))
    letter = letterbox_gpu(images)
    weights = []
    for index in range(letter.shape[0]):
        output = engine.infer(letter[index : index + 1])
        weights.append(dark_weights_from_logits(output, orig_hw, dark_class_id))
    return torch.cat(weights, dim=0)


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
