"""Object protection (#57): keep recognizable objects out of the dark-region weight.

With a protector the pipeline fuses with ``W' = W × (1 − M)``, where ``M`` is
the probability that a pixel belongs to an object that COCO-pretrained
YOLO26n-seg finds with confidence above ``config.PROTECT_CONF``. Dark objects,
such as a dark car body, would otherwise be marked as dark regions and
brightened by CLAHE.

The engine is exported end to end (``scripts/export_engine.py --protector``,
``nms=False``): it returns a fixed 300 candidates, ``[x1, y1, x2, y2, conf,
cls, 32 mask coefficients]`` in letterbox pixels, plus the mask prototypes.
Nothing waits for the host, so the protector runs on its own CUDA stream next
to the dark segmenter.

Masks follow Ultralytics' ``process_mask``: the mask logits (coefficients
times prototypes) of the ``config.PROTECT_MAX_OBJECTS`` most confident
candidates are resized to the letterbox and cut to their boxes there. Their
union is the per-pixel maximum over the candidates above the threshold; only
that map is cut out of the padding and resized to the frame (bilinear, like
the dark weight), and ``M`` is its sigmoid, so object edges stay soft. Cutting
the boxes at the prototype resolution instead (a quarter of the letterbox)
lost a band of about one prototype pixel around objects that fill their box.
A fixed number of candidates keeps the shapes fixed, so nothing waits for the
host.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from rmvaes.config import PROTECT_CONF, PROTECT_MAX_OBJECTS, SEGMENTER_IMGSZ
from rmvaes.paths import PROTECTOR_WEIGHTS
from rmvaes.segmenter import _engine_at, _read_engine_header, letterbox_geometry, letterbox_gpu

_OUTSIDE = -1e4
"""Mask logit outside a candidate's box or below the threshold; its sigmoid is exactly 0 in float32."""


@dataclass(frozen=True)
class Protector:
    """An exported object protector.

    Attributes:
        engine: End-to-end FP16 TensorRT engine.
        names: Class id to COCO name, from the engine's metadata.
        conf: Confidence threshold of the object mask.
    """

    engine: Path
    names: dict[int, str]
    conf: float = PROTECT_CONF


class ObjectMasks(NamedTuple):
    """Protector output for a batch.

    Attributes:
        mask: Object probability ``M``, shape ``(N, 1, H, W)``, in ``[0, 1]``.
        detections: Every candidate, shape ``(N, 300, 6)``: ``x1, y1, x2, y2``
            in frame pixels, confidence, class id. Not thresholded.
    """

    mask: torch.Tensor
    detections: torch.Tensor


def load_protector(weights: str | Path = PROTECTOR_WEIGHTS, conf: float = PROTECT_CONF) -> Protector:
    """Find the protector's engine beside its weights and read its class names.

    Args:
        weights: ``.pt`` path; only its sibling ``.engine`` is read.
        conf: Confidence threshold of the object mask.

    Returns:
        protector: Ready for :func:`detect_objects`.

    Raises:
        FileNotFoundError: The engine has not been exported.
        ValueError: The engine is not an end-to-end segmentation export.
    """
    engine = Path(weights).with_suffix(".engine")
    if not engine.is_file():
        raise FileNotFoundError(
            f"找不到保護模型的 engine：{engine}。請先執行：uv run python scripts/export_engine.py --protector"
        )
    _offset, metadata = _read_engine_header(engine)
    if metadata.get("task") != "segment" or not metadata.get("end2end"):
        raise ValueError(f"{engine} 不是 end-to-end 的實例分割 engine，請用 scripts/export_engine.py --protector 重新匯出")
    names = {int(key): str(value) for key, value in metadata.get("names", {}).items()}
    return Protector(engine=engine, names=names, conf=conf)


def object_logits(
    candidates: torch.Tensor,
    protos: torch.Tensor,
    letter_hw: tuple[int, int],
    frame_hw: tuple[int, int],
    conf: float,
    imgsz: int = SEGMENTER_IMGSZ,
    max_objects: int = PROTECT_MAX_OBJECTS,
) -> torch.Tensor:
    """Union of the kept candidates' mask logits, at frame resolution.

    Args:
        candidates: One image's engine rows, shape ``(K, 6 + C)`` with ``K >= 1``,
            letterbox pixels, sorted by confidence (as the end-to-end head returns them).
        protos: Mask prototypes, shape ``(C, h, w)``.
        letter_hw: Letterbox ``(height, width)`` the engine read.
        frame_hw: Frame ``(height, width)``.
        conf: Candidates with confidence above it are kept, as Ultralytics does.
        imgsz: Letterbox target, for the padding.
        max_objects: Only the first this many candidates are considered.

    Returns:
        logits: Shape ``(1, 1, H, W)``, float32; positive inside an object.
    """
    channels, mask_h, mask_w = protos.shape
    rows = candidates[:max_objects].float()
    logits = (rows[:, 6:] @ protos.float().reshape(channels, -1)).reshape(1, -1, mask_h, mask_w)
    logits = F.interpolate(logits, size=letter_hw, mode="bilinear", align_corners=False)[0]
    x1, y1, x2, y2 = rows[:, :4].T[:, :, None, None]
    cols = torch.arange(letter_hw[1], device=rows.device, dtype=rows.dtype)[None, None, :]
    lines = torch.arange(letter_hw[0], device=rows.device, dtype=rows.dtype)[None, :, None]
    inside = (cols >= x1) & (cols < x2) & (lines >= y1) & (lines < y2) & (rows[:, 4] > conf)[:, None, None]
    union = torch.where(inside, logits, _OUTSIDE).amax(dim=0)[None, None]
    new_h, new_w, top, _bottom, left, _right = letterbox_geometry(*frame_hw, imgsz)
    union = union[..., top : top + new_h, left : left + new_w]
    return F.interpolate(union, size=frame_hw, mode="bilinear", align_corners=False)


def frame_detections(
    candidates: torch.Tensor, frame_hw: tuple[int, int], imgsz: int = SEGMENTER_IMGSZ
) -> torch.Tensor:
    """Move the candidates' boxes from letterbox to frame pixels.

    Args:
        candidates: Shape ``(K, 6 + C)``.
        frame_hw: Frame ``(height, width)``.
        imgsz: Letterbox target.

    Returns:
        detections: Shape ``(K, 6)``: box, confidence, class id.
    """
    new_h, new_w, top, _bottom, left, _right = letterbox_geometry(*frame_hw, imgsz)
    rows = candidates[:, :6].float().clone()
    offset = rows.new_tensor([left, top] * 2)
    scale = rows.new_tensor([frame_hw[1] / new_w, frame_hw[0] / new_h] * 2)
    rows[:, :4] = (rows[:, :4] - offset) * scale
    return rows


def detect_objects(images: torch.Tensor, protector: Protector, conf: float | None = None) -> ObjectMasks:
    """Run the protector on the current CUDA stream; nothing waits for the host.

    Args:
        images: BT.709-encoded RGB, shape ``(N, 3, H, W)``, in ``[0, 1]``, on
            CUDA; the dark segmenter's input.
        protector: From :func:`load_protector`.
        conf: Threshold of the object mask; ``protector.conf`` when ``None``.

    Returns:
        objects: Object probability and every candidate.

    Raises:
        RuntimeError: ``images`` is not on CUDA.
    """
    if images.device.type != "cuda":
        raise RuntimeError("detect_objects 需要 CUDA 上的 TensorRT engine。")
    engine = _engine_at(protector.engine, images.device, " --protector")
    threshold = protector.conf if conf is None else conf
    frame_hw = (int(images.shape[-2]), int(images.shape[-1]))
    letter = letterbox_gpu(images)
    letter_hw = (int(letter.shape[-2]), int(letter.shape[-1]))
    masks, detections = [], []
    for index in range(letter.shape[0]):
        candidates, protos = engine.infer_all(letter[index : index + 1])
        masks.append(object_logits(candidates[0], protos[0], letter_hw, frame_hw, threshold).sigmoid())
        detections.append(frame_detections(candidates[0], frame_hw))
    return ObjectMasks(torch.cat(masks), torch.stack(detections))
