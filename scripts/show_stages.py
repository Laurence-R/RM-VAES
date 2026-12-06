"""Draw every pipeline stage of a few LOD frames side by side, with and without object protection (#57).

    uv run python scripts/show_stages.py --data-root D:/datasets --output runs/2026-12-07-protector-lod/stages 1426 2156 178 3268

Each frame becomes one JPEG of eight panels:

1. the ``RAW_dark`` input, 2. the denoised frame, 3. the high-bit-depth CLAHE branch,
4. the dark weight ``W``, 5. the object mask ``M``, 6. ``W' = W × (1 − M)``,
7. the output without protection, 8. the output with protection.

Images are shown as their BT.709-encoded values, without stretching; weights and
masks are heat maps over the gray denoised frame, with the LOD boxes in green.
The panels are for looking at, not results: keep them out of version control.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from rmvaes.datasets.layout import IMAGE_SETS
from rmvaes.datasets.lod import read_voc_boxes
from rmvaes.encoding import decode_tensor, encode_tensor
from rmvaes.eval.detection import LOD_CLASSES
from rmvaes.io import load_hdr_image
from rmvaes.paths import PROTECTOR_WEIGHTS, SEGMENTER_WEIGHTS
from rmvaes.pipeline import _denoise_stage, process_batch
from rmvaes.protector import load_protector
from rmvaes.segmenter import load_segmenter

SCALE = 0.4


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="畫出管線各階段（含物體保護）的對照圖（#57）")
    parser.add_argument("ids", nargs="+", help="LOD 影像編號，例如 1426 2156")
    parser.add_argument("--data-root", required=True, type=Path, help="放 LOD/ 的資料根目錄")
    parser.add_argument("--output", required=True, type=Path, help="輸出資料夾（不進版控）")
    parser.add_argument("--weights", default=SEGMENTER_WEIGHTS, type=Path, help="HBD 暗區分割模型")
    parser.add_argument("--protector", default=PROTECTOR_WEIGHTS, type=Path, help="物體保護模型 .pt，engine 放在旁邊")
    return parser.parse_args()


def to_bgr(image: torch.Tensor) -> np.ndarray:
    """uint8 BGR view of an encoded RGB batch of one.

    Args:
        image: RGB in ``[0, 1]``, shape ``(1, 3, H, W)``.

    Returns:
        view: ``(H, W, 3)`` uint8 BGR.
    """
    rgb = (image[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def heat(weight: torch.Tensor, base: np.ndarray) -> np.ndarray:
    """Heat map of a weight over a gray frame.

    Args:
        weight: ``(1, 1, H, W)`` in ``[0, 1]``.
        base: ``(H, W, 3)`` uint8 BGR background.

    Returns:
        view: ``(H, W, 3)`` uint8 BGR.
    """
    color = cv2.applyColorMap((weight[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return (0.25 * base + 0.75 * color).astype(np.uint8)


def label(view: np.ndarray, text: str, boxes: list[list[float]] | None = None) -> np.ndarray:
    """Add a title bar and, optionally, boxes.

    Args:
        view: ``(H, W, 3)`` uint8 BGR.
        text: Title.
        boxes: xyxy boxes in frame pixels.

    Returns:
        view: A labeled copy.
    """
    view = view.copy()
    for x1, y1, x2, y2 in boxes or []:
        cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), (80, 255, 80), 2)
    cv2.rectangle(view, (0, 0), (view.shape[1], 64), (0, 0, 0), -1)
    cv2.putText(view, text, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return view


def main() -> None:
    """Write one eight-panel JPEG per frame."""
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = load_segmenter(args.weights).to(device)
    protector = load_protector(args.protector)
    image_folder = IMAGE_SETS["lod-raw-dark"][0]
    with torch.inference_mode():
        for frame in args.ids:
            path = args.data_root / image_folder / f"{frame}.png"
            hdr = load_hdr_image(str(path))
            if hdr is None:
                raise FileNotFoundError(f"讀不到影像：{path}")
            hdr = hdr.to(device)[None]
            boxes = [box for name, box in read_voc_boxes(
                args.data_root / "LOD" / "RAW-dark-Annotations" / f"{frame}.xml") if name in LOD_CLASSES]
            denoised = encode_tensor(_denoise_stage(decode_tensor(hdr), None, True)[0])
            plain = process_batch(hdr, model, previews=True)
            protected = process_batch(hdr, model, previews=True, protector=protector)
            gray = cv2.cvtColor(cv2.cvtColor(to_bgr(denoised), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            top = [
                label(to_bgr(hdr), "1 RAW_dark input"),
                label(to_bgr(denoised), "2 denoised"),
                label(to_bgr(plain.clahe), "3 HBD CLAHE"),
                label(heat(plain.mask, gray), "4 W dark weight", boxes),
            ]
            bottom = [
                label(heat(protected.objects, gray), "5 M objects (YOLO-seg)", boxes),
                label(heat(protected.mask, gray), "6 W' = W(1-M)", boxes),
                label(to_bgr(plain.fused), "7 fused, no protection"),
                label(to_bgr(protected.fused), "8 fused, protected"),
            ]
            panel = cv2.resize(np.vstack([np.hstack(top), np.hstack(bottom)]), None, fx=SCALE, fy=SCALE,
                               interpolation=cv2.INTER_AREA)
            target = args.output / f"stages_{frame}.jpg"
            cv2.imwrite(str(target), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"已寫出 {target}")


if __name__ == "__main__":
    main()
