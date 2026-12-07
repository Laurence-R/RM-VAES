"""Run the RM-VAES high-bit-depth pipeline over a folder of 16-bit LOD ``RAW_dark`` PNGs.

    uv run python scripts/run_pipeline.py
    uv run python scripts/run_pipeline.py --input ./input-images --output ./output-images-hbd
    uv run python scripts/run_pipeline.py --no-denoise --output ./output-images-hbd-raw
    uv run python scripts/run_pipeline.py --protect --output ./output-images-hbd-protect
    uv run python scripts/run_pipeline.py --otsu --output ./output-images-hbd-otsu
"""

from __future__ import annotations

import argparse

from rmvaes.batch import process_folder
from rmvaes.config import CHUNK_SIZE
from rmvaes.device import get_device
from rmvaes.paths import PROTECTOR_WEIGHTS, SEGMENTER_WEIGHTS
from rmvaes.protector import load_protector
from rmvaes.segmenter import load_segmenter


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="RM-VAES 高位元前處理：16-bit RAW_dark 資料夾 → 16-bit PNG（BT.709 編碼）")
    parser.add_argument("--input", default="./input-images", help="HDR 輸入資料夾")
    parser.add_argument("--output", default="./output-images-hbd", help="16-bit 輸出資料夾")
    parser.add_argument("--pattern", default="*.png", help="輸入檔名 glob，預設 *.png")
    parser.add_argument("--weights", default=str(SEGMENTER_WEIGHTS), help="暗區分割 .pt，engine 放在旁邊")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="每輪載入張數，預設 32")
    parser.add_argument("--no-denoise", action="store_true", help="跳過雜訊估計與降噪（#59 的消融）")
    parser.add_argument("--otsu", action="store_true", help="暗區權重改用亮度的 Otsu 門檻，不載入分割模型（#58 的消融）")
    parser.add_argument("--protect", action="store_true", help="用 YOLO-seg 把物體從暗區權重扣掉（#57 的消融）")
    parser.add_argument("--protector", default=str(PROTECTOR_WEIGHTS), help="物體保護模型 .pt，engine 放在旁邊")
    return parser.parse_args()


def main() -> None:
    """Process the folder in chunks: load, GPU pipeline, save, release."""
    args = parse_args()
    device = get_device()
    model = None
    if not args.otsu:
        print(f"載入 {args.weights}...")
        model = load_segmenter(args.weights).to(device)
    protector = load_protector(args.protector) if args.protect else None
    process_folder(
        args.input, args.output, model, device, args.pattern, args.chunk_size,
        denoise=not args.no_denoise, protector=protector, weight_source="otsu" if args.otsu else "segmenter",
    )


if __name__ == "__main__":
    main()
