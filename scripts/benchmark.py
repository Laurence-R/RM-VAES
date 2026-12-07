"""Measure RM-VAES stage latency with CUDA events and save the chart.

    uv run python scripts/benchmark.py --input ./input-images --output ./benchmark-charts --limit 100
"""

from __future__ import annotations

import argparse

from rmvaes.benchmark import E2E_LABEL, STAGE_ORDER, collect_timings, save_charts, stage_percentile
from rmvaes.device import get_device
from rmvaes.io import get_image_paths
from rmvaes.paths import PROTECTOR_WEIGHTS, SEGMENTER_WEIGHTS
from rmvaes.protector import load_protector
from rmvaes.segmenter import load_segmenter


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="以 CUDA Event 測量 GPU 前處理各階段延遲並繪圖。")
    parser.add_argument("--input", default="./input-images", help="HDR 輸入資料夾")
    parser.add_argument("--output", default="./benchmark-charts", help="圖表輸出資料夾")
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="最多計時幾張。少量影像一次載入 GPU，預設 200。",
    )
    parser.add_argument("--weights", default=str(SEGMENTER_WEIGHTS), help="暗區分割 .pt")
    parser.add_argument(
        "--reuse-noise",
        action="store_true",
        help="先估好每張的雜訊再計時（像影片的後續幀），雜訊估計不計入",
    )
    parser.add_argument("--no-denoise", action="store_true", help="不估雜訊也不降噪（#59 的消融）")
    parser.add_argument("--otsu", action="store_true", help="暗區權重改用亮度的 Otsu 門檻，不載入分割模型（#58 的消融）")
    parser.add_argument("--protect", action="store_true", help="加上 YOLO-seg 物體保護（#57 的消融）")
    parser.add_argument("--protector", default=str(PROTECTOR_WEIGHTS), help="物體保護模型 .pt")
    return parser.parse_args()


def main() -> None:
    """Load images, measure GPU stages with CUDA events, and save charts."""
    args = parse_args()
    device = get_device()
    if device.type != "cuda":
        raise RuntimeError("benchmark 需要 CUDA Event，目前裝置不是 NVIDIA GPU。")

    image_paths = get_image_paths(args.input, "*.png")
    if not image_paths:
        print(f"在 {args.input} 中找不到任何影像。")
        return
    if args.limit < 1:
        raise ValueError("--limit 必須大於 0。")

    selected = image_paths[: args.limit]
    print(
        f"找到 {len(image_paths)} 張影像，一次載入並計時前 {len(selected)} 張；"
        "CUDA Event 只計演算法。"
    )
    model = None if args.otsu else load_segmenter(args.weights).to(device)
    protector = load_protector(args.protector) if args.protect else None
    timings, resources = collect_timings(
        selected, model, device, reuse_noise=args.reuse_noise, denoise=not args.no_denoise, protector=protector,
        weight_source="otsu" if args.otsu else "segmenter",
    )
    if not timings:
        print("沒有成功計時的影像，結束。")
        return
    p50 = stage_percentile(timings, 50)
    p99 = stage_percentile(timings, 99)
    print("\n階段延遲 P50 / P99 (ms)；RM-VAES 是牆鐘時間:")
    for label in (E2E_LABEL, *STAGE_ORDER):
        print(f"  {label}: {p50[label]:.3f} / {p99[label]:.3f}")
    print(
        "每張平均  "
        f"峰值顯存 {resources.get('peak_vram_mb')} MB  "
        f"GPU {resources.get('gpu_util_pct')}%  "
        f"功率 {resources.get('power_w')} W  "
        f"能量 {resources.get('energy_j')} J  "
        f"重疊 P50 {resources.get('overlap_p50_ms')} ms"
    )

    output_path = save_charts(timings, args.output)
    print(f"\n圖表已儲存: {output_path}")


if __name__ == "__main__":
    main()
