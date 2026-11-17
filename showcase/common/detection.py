"""Detector inference and class-name mapping for the showcase exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

COCO_TO_LOD = {
    "motorcycle": "motorbike",
    "tv": "tvmonitor",
    "dining table": "diningtable",
}


def map_class_name(name: str) -> str:
    """Map a COCO class name onto the LOD label set.

    Args:
        name: Class name from a detector checkpoint.

    Returns:
        lod_name: LOD name when a mapping exists, otherwise the original name.
    """
    return COCO_TO_LOD.get(name, name)


def predictions_for(
    model: Any,
    source: Path,
    conf: float,
    device: str,
    map_names: bool = True,
) -> list[dict[str, Any]]:
    """Run one detector and convert boxes to manifest records.

    Args:
        model: Ultralytics YOLO model.
        source: Image file.
        conf: Confidence threshold.
        device: Ultralytics device string.
        map_names: Rename COCO classes onto the LOD label set. The ROD page
            leaves this off so a stock detector keeps its own class names.

    Returns:
        predictions: Class, confidence, and ``xyxy`` in that image's pixels.
    """
    results = model.predict(str(source), conf=conf, device=device, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []

    names = model.names
    xyxy = boxes.xyxy.detach().cpu().numpy()
    scores = boxes.conf.detach().cpu().numpy()
    class_ids = boxes.cls.detach().cpu().numpy().astype(int)
    records: list[dict[str, Any]] = []
    for index in range(len(xyxy)):
        raw_name = names[int(class_ids[index])]
        class_name = map_class_name(str(raw_name)) if map_names else str(raw_name)
        records.append(
            {
                "cls": class_name,
                "conf": round(float(scores[index]), 4),
                "xyxy": [round(float(value), 1) for value in xyxy[index]],
            }
        )
    return records
