"""The HDR-to-LDR methods compared in experiment A.

Every method takes the same HDR batch, ``(N, 3, H, W)`` float32 RGB in
``[0, 1]``, and returns an LDR batch of the same shape. ``baseline`` is not
here because it does not start from the HDR input (LOD uses the camera's JPEG,
ROD the simplified ISP in :mod:`rmvaes.baselines.isp`).

| name       | what it does                                   | question it answers                  |
| ---------- | ---------------------------------------------- | ------------------------------------ |
| ``linear`` | per-image min-max                              | is range scaling alone enough?       |
| ``reinhard`` | Reinhard tone mapping                        | does the gain come from tone mapping? |
| ``clahe``  | Y-channel CLAHE on the whole image, then Reinhard | does the dark mask matter?        |
| ``l-r``    | the full RM-VAES pipeline                      |                                      |
"""

from __future__ import annotations

import numpy as np
import torch
from ultralytics import YOLO

from rmvaes.enhance import apply_clahe_gpu
from rmvaes.pipeline import process_batch
from rmvaes.tonemap import linear_tm_gpu, reinhard_tm_gpu

HDR_METHODS = ("linear", "reinhard", "clahe", "l-r")


def render(method: str, hdr: torch.Tensor, segmenter: YOLO | None = None) -> torch.Tensor:
    """Turn an HDR batch into LDR with one method.

    Args:
        method: One of ``HDR_METHODS``.
        hdr: Tensor of shape ``(N, 3, H, W)``, float32 RGB in ``[0, 1]``.
        segmenter: Dark-region segmenter on ``hdr``'s device; needed for ``l-r``.

    Returns:
        ldr: Tensor of the same shape in ``[0, 1]``.

    Raises:
        ValueError: Unknown method, or ``l-r`` without a segmenter.
    """
    if method == "linear":
        return linear_tm_gpu(hdr, gamma=1.0)
    if method == "reinhard":
        return reinhard_tm_gpu(hdr, gamma=1.0)
    if method == "clahe":
        return reinhard_tm_gpu(apply_clahe_gpu(hdr), gamma=1.0)
    if method == "l-r":
        if segmenter is None:
            raise ValueError("l-r 需要暗區分割模型")
        return process_batch(hdr, segmenter).fused
    raise ValueError(f"未知的方法：{method}")


def to_uint8(ldr: torch.Tensor) -> np.ndarray:
    """Round an LDR batch to 8 bits on the CPU.

    Args:
        ldr: Tensor of shape ``(N, 3, H, W)`` in ``[0, 1]``.

    Returns:
        images: uint8 array of shape ``(N, H, W, 3)``, RGB order.
    """
    return ldr.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
