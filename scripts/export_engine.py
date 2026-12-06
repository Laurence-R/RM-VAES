"""Export the dark-region segmenter, or the object protector, to an FP16 TensorRT engine for this GPU.

The engine is dynamic, FP16, and written beside the weights, by default
``weights/yolo26n-sem-dark-hbd.pt``. It only runs on the GPU that built it.
Run this once after installing TensorRT:

    uv run python scripts/export_engine.py [--weights other.pt]
    uv run python scripts/export_engine.py --protector    # weights/yolo26n-seg.pt (#57)

The protector is exported end to end (``nms=False``): YOLO26's one-to-one head
returns 300 sorted candidates, so the pipeline needs no NMS and never waits
for the host. Ultralytics downloads ``yolo26n-seg.pt`` by name when missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import ultralytics.engine.exporter as exporter
from ultralytics import YOLO

from rmvaes.paths import PROTECTOR_WEIGHTS, SEGMENTER_WEIGHTS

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
    parser = argparse.ArgumentParser(description="把暗區分割模型匯出成這張 GPU 的 FP16 TensorRT engine（放在權重旁邊）")
    parser.add_argument("--weights", default=None, type=Path, help="模型 .pt，預設是暗區分割模型或保護模型")
    parser.add_argument("--protector", action="store_true", help="匯出物體保護模型（end-to-end，不需 NMS）")
    args = parser.parse_args()
    if args.protector:
        weights = args.weights or PROTECTOR_WEIGHTS
        weights.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(weights))  # a missing official checkpoint is downloaded to this path
        exported = model.export(format="engine", half=True, dynamic=True, imgsz=640, batch=1, device=0, nms=False)
        print(f"engine: {exported}")
        return
    weights = args.weights or SEGMENTER_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(weights)
    exporter.check_version = _keep_logits
    torch.onnx.export = _export_onnx
    model = YOLO(str(weights))
    exported = model.export(format="engine", half=True, dynamic=True, imgsz=640, batch=1, device=0)
    print(f"engine: {exported}")


if __name__ == "__main__":
    main()
