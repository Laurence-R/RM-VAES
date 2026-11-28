"""Detector inference, YOLO ground-truth reading, and class-name mapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

COCO_TO_LOD = {
    "motorcycle": "motorbike",
    "tv": "tvmonitor",
    "dining table": "diningtable",
}

LOD_CLASSES = ("bicycle", "bottle", "bus", "car", "chair", "diningtable", "motorbike", "tvmonitor")
"""The eight LOD classes; all are scored in experiment A."""

COCO_FOR_LOD = {name: name for name in ("bicycle", "bottle", "bus", "car", "chair")} | COCO_TO_LOD
"""COCO class name to LOD class for every LOD class. Other COCO classes are not scored."""

ROD_CLASSES = ("Car", "Pedestrian", "Truck", "Tram")
"""Scored ROD classes. ROD's ``Tram`` boxes are buses (checked on the tuning frames)."""

ROD_IGNORED = ("Cyclist",)
"""ROD classes with no COCO counterpart; their boxes become ignore regions for every class."""

COCO_FOR_ROD = {"car": "Car", "person": "Pedestrian", "truck": "Truck", "bus": "Tram"}
"""COCO class name to scored ROD class. Other COCO classes are not scored."""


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
    """Run one detector and convert boxes to plain records.

    Args:
        model: Ultralytics YOLO model.
        source: Image file.
        conf: Confidence threshold.
        device: Ultralytics device string.
        map_names: Rename COCO classes onto the LOD label set. Turn this off
            so a stock detector keeps its own class names.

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


def load_class_names(yaml_path: Path) -> list[str]:
    """Read the class list from ``data.yaml`` without changing its order.

    Args:
        yaml_path: Dataset YAML. ``names`` is a list or an id-to-name mapping.

    Returns:
        names: Class names indexed by the YOLO class id.
    """
    import yaml

    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    return [str(name) for name in names]


def read_yolo_gt(label_path: Path, names: list[str]) -> list[dict[str, Any]]:
    """Read one YOLO label file as normalized ``xyxy`` boxes.

    Args:
        label_path: ``labels/{number}.txt``. Missing files yield no boxes.
        names: Class names aligned with the label ids.

    Returns:
        boxes: Ground-truth boxes in 0–1 coordinates, with ``normalized`` set.
    """
    if not label_path.is_file():
        return []
    boxes: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, width, height = (float(value) for value in parts[1:5])
        name = names[class_id] if 0 <= class_id < len(names) else str(class_id)
        boxes.append(
            {
                "cls": map_class_name(name),
                "xyxy": [
                    round(cx - width / 2, 6),
                    round(cy - height / 2, 6),
                    round(cx + width / 2, 6),
                    round(cy + height / 2, 6),
                ],
                "normalized": True,
            }
        )
    return boxes
