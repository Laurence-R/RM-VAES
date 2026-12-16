"""Latency of the learnable ROD preprocessing operators on this GPU, at the detector's resolution.

Times each operator in FP32 at 928 x 1440 (batch 1) with CUDA events, the denoiser on the four Bayer
planes and the tone curve on ``half_rgb``:

* ``global``: inference with the learned global parameter;
* ``map``: inference with a low-resolution parameter map (1/16 of the planes: 58 x 90), upsampled;
* ``train``: forward and backward with the map, as one training step costs without the detector.

``pre-fixed`` and ``pre-predict`` time the whole preprocessing of #121 (square-root codes of the four planes
to the detector's RGB): global parameters only, or with the parameter predictor making its own maps; they
have no ``map`` mode, and ``train`` is forward and backward of the whole chain.

The operators are fixed arithmetic whose cost does not depend on the pixel values, so the input
is random DN rather than ROD frames.

Usage::

    uv run python scripts/benchmark_operators.py --op denoise
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rmvaes.datasets.rod import RAW_HEIGHT, RAW_WIDTH
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.preprocess import RodPreprocessor
from rmvaes.raw_denoise import RawDenoiser
from rmvaes.tone_curve import ToneCurve

OPERATORS = ("denoise", "tone", "pre-fixed", "pre-predict")
MAP_STRIDE = 16
MODES = ("global", "map", "train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="量 ROD 前處理算子在偵測器解析度上的延遲（batch 1，FP32）")
    parser.add_argument("--op", required=True, choices=OPERATORS, help="要量的算子")
    parser.add_argument("--repeats", default=500, type=int, help="每種模式量幾次")
    parser.add_argument("--warmup", default=50, type=int, help="正式量測前的暖機次數")
    parser.add_argument("--name", default=None, help="run 名稱，預設 latency-op-<算子>")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path)
    return parser.parse_args()


def build(op: str, device: torch.device) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor | None]:
    """The operator, an input, and a parameter map for it.

    Args:
        op: One of :data:`OPERATORS`.
        device: Where to run.

    Returns:
        module: The operator.
        x: Its input, batch 1, at the detector's resolution.
        param_map: A low-resolution map of its parameters, or ``None`` for the whole preprocessing.
    """
    height, width = RAW_HEIGHT // 2, RAW_WIDTH // 2
    small = (height // MAP_STRIDE, width // MAP_STRIDE)
    g = torch.Generator(device=device).manual_seed(0)
    if op == "denoise":
        x = 1e5 * torch.rand((1, 4, height, width), generator=g, device=device)
        return RawDenoiser().to(device), x, 0.1 * torch.randn((1, 1, *small), generator=g, device=device)
    if op == "tone":
        model = ToneCurve()
        x = 1e5 * torch.rand((1, 3, height, width), generator=g, device=device)
        return model.to(device), x, 0.1 * torch.randn((1, model.segments, *small), generator=g, device=device)
    if op in ("pre-fixed", "pre-predict"):
        x = torch.rand((1, 4, height, width), generator=g, device=device)  # square-root codes over 65535
        return RodPreprocessor(predict=op == "pre-predict").to(device), x, None
    raise ValueError(f"沒有這個算子：{op}")


def summary(times: list[float]) -> dict[str, float]:
    t = np.asarray(times)
    return {"p50_ms": float(np.percentile(t, 50)), "p99_ms": float(np.percentile(t, 99)), "mean_ms": float(t.mean())}


def time_mode(module: torch.nn.Module, x: torch.Tensor, param_map: torch.Tensor | None, mode: str,
              warmup: int, repeats: int) -> list[float]:
    """Milliseconds of each repeat of one mode, after ``warmup`` untimed runs."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for step in range(warmup + repeats):
        module.zero_grad(set_to_none=True)
        start.record()
        if param_map is None:
            args = (x,)
        else:
            args = (x, param_map.requires_grad_() if mode == "train" else param_map if mode == "map" else None)
        if mode == "train":
            module(*args).mean().backward()
        else:
            with torch.no_grad():
                module(*args)
        end.record()
        torch.cuda.synchronize()
        if step >= warmup:
            times.append(start.elapsed_time(end))
    return times


def main() -> None:
    """Time the operator in every mode and log P50, P99, and mean."""
    args = parse_args()
    device = torch.device("cuda:0")
    module, x, param_map = build(args.op, device)
    modes = MODES if param_map is not None else tuple(m for m in MODES if m != "map")
    cfg = {"op": args.op, "shape": list(x.shape), "map_shape": None if param_map is None else list(param_map.shape),
           "precision": "fp32",
           "repeats": args.repeats, "warmup": args.warmup, "gpu": torch.cuda.get_device_name(device)}
    with start_run(name=args.name or f"latency-op-{args.op}", experiment="operator-latency", config=cfg,
                   runs_dir=args.runs_dir) as run:
        result = {mode: summary(time_mode(module, x, param_map, mode, args.warmup, args.repeats)) for mode in modes}
        run.log_metrics("synthetic", overall={f"{mode}_{key}": value for mode, stats in result.items()
                                              for key, value in stats.items()})
        for mode, stats in result.items():
            print(f"{mode:7s} P50 {stats['p50_ms']:.2f} ms  P99 {stats['p99_ms']:.2f} ms  平均 {stats['mean_ms']:.2f} ms")


if __name__ == "__main__":
    main()
