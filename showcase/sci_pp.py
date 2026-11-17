"""SCI++ (TPAMI 2025) inference for the LOD comparison page.

The network is the upstream ``Finetunemodel`` in ``third_party/SCI/TPAMI``.
Test-time enhancement uses that single illumination block. This module only
loads the weights, times the forward pass, and writes the restored image.
"""

from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TPAMI_DIR = ROOT / "third_party" / "SCI" / "TPAMI"
WEIGHTS = TPAMI_DIR / "weights" / "weights_1_3500.pt"

_FINETUNE: Any = None


def _finetune_class() -> Any:
    """Load the upstream ``Finetunemodel`` class without editing it.

    Returns:
        cls: Official fine-tune network class.

    Raises:
        FileNotFoundError: The TPAMI sources are not in ``third_party/SCI``.
        RuntimeError: ``einops``, which the upstream file imports, is missing.
    """
    global _FINETUNE
    if _FINETUNE is not None:
        return _FINETUNE
    model_path = TPAMI_DIR / "model.py"
    if not model_path.is_file():
        raise FileNotFoundError(f"缺少 SCI++ 程式：{model_path}")
    tpami = str(TPAMI_DIR)
    if tpami not in sys.path:
        sys.path.insert(0, tpami)
    try:
        import einops  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("SCI++ 需要 einops，請先安裝再開始測試。") from exc
    spec = importlib.util.spec_from_file_location("sci_tpami_model", model_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"無法載入 SCI++ 程式：{model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _FINETUNE = module.Finetunemodel
    return _FINETUNE


def load_model(device: Any) -> Any:
    """Build the single-block SCI++ model and move it to ``device``.

    Args:
        device: Torch device. CUDA is used when the export is on a GPU.

    Returns:
        model: Eval-mode network. ``forward`` returns illumination and the restored image.

    Raises:
        FileNotFoundError: ``weights_1_3500.pt`` is not next to the TPAMI code.
    """
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"缺少 SCI++ 權重：{WEIGHTS}")
    import torch

    finetune = _finetune_class()
    model = finetune(str(WEIGHTS))
    model.to(device)
    model.eval()
    return model


def _forward(model: Any, tensor: Any, device: Any) -> None:
    """Run one untimed forward and wait for the GPU to finish.

    Args:
        model: Network from :func:`load_model`.
        tensor: Float RGB batch.
        device: Device the model is on.
    """
    import torch

    with torch.no_grad():
        model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()


def warmup(model: Any, device: Any) -> None:
    """Run one small forward pass so the timed images exclude the first launch.

    Args:
        model: Network from :func:`load_model`.
        device: Same device the model is on.
    """
    import torch

    _forward(model, torch.zeros(1, 3, 64, 64, device=device), device)


def warmup_image(model: Any, bgr: np.ndarray, device: Any) -> None:
    """Run one untimed forward at this frame's resolution.

    CUDA kernel selection depends on the image size. The timed passes start
    after this call, matching the preprocess benchmark that warms up first.

    Args:
        model: Network from :func:`load_model`.
        bgr: One paired LDR frame.
        device: Same device the model is on.
    """
    _forward(model, _rgb_tensor(bgr, device), device)


def _rgb_tensor(bgr: np.ndarray, device: Any) -> Any:
    """Turn one OpenCV image into a float RGB batch in ``[0, 1]``.

    Args:
        bgr: Image from ``cv2.imread``. 16-bit LDR is scaled the same way as the page.
        device: Destination device.

    Returns:
        tensor: Shape ``1x3xHxW``.
    """
    import cv2
    import torch

    image = bgr
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.dtype == np.uint16:
        image = (image.astype(np.uint32) * 255 // 65535).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb))
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).float().div(255.0)
    return tensor.to(device)


def enhance_bgr(model: Any, bgr: np.ndarray, device: Any) -> tuple[np.ndarray, float]:
    """Restore one LDR frame and time only the enhancement forward.

    The saved image is the reflectance ``r`` from the official test script,
    not the illumination map.

    Args:
        model: Network from :func:`load_model`.
        bgr: Paired LDR, the same frame baseline shows as ISP.
        device: Device used for the CUDA events. CPU uses a wall clock.

    Returns:
        restored: BGR uint8 image, same height and width as ``bgr``.
        milliseconds: Forward time. Load and the copy back to CPU are outside the events.
    """
    import cv2
    import torch

    tensor = _rgb_tensor(bgr, device)
    with torch.no_grad():
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start.record()
            _illumination, restored = model(tensor)
            end.record()
            torch.cuda.synchronize()
            milliseconds = float(start.elapsed_time(end))
        else:
            import time

            started = time.perf_counter()
            _illumination, restored = model(tensor)
            milliseconds = (time.perf_counter() - started) * 1000.0
    array = restored[0].detach().float().clamp(0, 1).cpu().numpy()
    rgb = np.clip(np.transpose(array, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), milliseconds


def frames_per_second(samples_ms: list[float]) -> float | None:
    """Convert forward times into frames per second.

    Args:
        samples_ms: Per-image enhancement times. Non-positive samples are ignored.

    Returns:
        fps: ``1000 / median(ms)``, or ``None`` when nothing was timed.
    """
    positive = [float(sample) for sample in samples_ms if sample and float(sample) > 0]
    if not positive:
        return None
    return round(1000.0 / statistics.median(positive), 2)
