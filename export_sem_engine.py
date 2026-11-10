"""Export the dark-region segmenter to an FP16 TensorRT engine for this GPU.

The engine is dynamic, FP16, and written beside ``yolo26n-sem-dark.pt``.
It only runs on the GPU that built it. Run this once after installing TensorRT:

    uv run python export_sem_engine.py
"""

from __future__ import annotations

from pathlib import Path

import torch
import ultralytics.engine.exporter as exporter
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parent / "yolo26n-sem-dark.pt"
_CHECK_VERSION = exporter.check_version


def _keep_logits(current: str = "0.0.0", required: str = "0.0.0", **kwargs: object) -> bool:
    """Tell the exporter this TensorRT build should emit logits, not a class map.

    Ultralytics bakes ``argmax`` into the engine on TensorRT 10. The live
    pipeline has to match ``predict()``, which removes letterbox padding with
    bilinear sampling and only then takes ``argmax``. A baked class map can
    only be resized with nearest neighbors, and that moves the dark-region edge.
    """
    if str(current) == "tensorrt" or str(current).startswith("tensorrt-cu"):
        return False
    return _CHECK_VERSION(current, required, **kwargs)


def _mark_output_spatial(dynamic: dict | None) -> dict | None:
    """Give the semantic logits the same spatial dynamic axes as the image.

    Ultralytics marks only the input for a semantic model. The letterbox size
    changes with aspect ratio, so the ``(N, classes, H, W)`` output has to
    follow ``H`` and ``W``.
    """
    if not dynamic or "images" not in dynamic or "output0" in dynamic:
        return dynamic
    dynamic["output0"] = {0: "batch", 2: "height", 3: "width"}
    return dynamic


_ONNX_EXPORT = torch.onnx.export


def _export_onnx(*args: object, **kwargs: object):
    """Patch ONNX export so the semantic output is spatially dynamic."""
    axes = kwargs.get("dynamic_axes")
    if isinstance(axes, dict):
        kwargs["dynamic_axes"] = _mark_output_spatial(axes)
    return _ONNX_EXPORT(*args, **kwargs)


def main() -> None:
    """Build a dynamic FP16 engine for the rectangular letterboxes ``predict`` uses."""
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    exporter.check_version = _keep_logits
    torch.onnx.export = _export_onnx
    model = YOLO(str(WEIGHTS))
    exported = model.export(format="engine", half=True, dynamic=True, imgsz=640, batch=1, device=0)
    print(f"engine: {exported}")


if __name__ == "__main__":
    main()
