"""Measure GPU stage latency with CUDA events and plot the results.

Load / upload / imwrite are excluded. Timing uses ``torch.cuda.Event``, not
``time.time()``.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from main_gpu import (
    YOLO_WEIGHTS,
    get_device,
    get_image_paths,
    load_all_hdr_images,
    process_batch_gpu,
    process_batch_profiled,
    upload_to_gpu,
)

STAGE_ORDER = (
    "Linear TM",
    "YOLO26-SEM-DARK",
    "CLAHE",
    "Gaussian Blur",
    "Fusion",
    "Reinhard TM",
)

STAGE_COLORS = {
    "Linear TM": "#2563EB",
    "YOLO26-SEM-DARK": "#7C3AED",
    "CLAHE": "#F59E0B",
    "Gaussian Blur": "#FDE68A",
    "Fusion": "#EF4444",
    "Reinhard TM": "#10B981",
}

BAR_IMAGE_LIMIT = 10
REALTIME_MS = 30.0
WARMUP_ITERS = 15
E2E_LABEL = "RM-VAES"


@dataclass
class ImageTiming:
    """Per-image GPU latency in milliseconds.

    Args:
        name: File name of the image.
        stages: Mapping from stage name to CUDA-event elapsed time in ms.
            CLAHE and the dark-mask branch can overlap, so their sum can
            exceed ``wall_ms``.
        wall_ms: End-to-end GPU wall-clock time of the streamed graph.
    """

    name: str
    stages: dict[str, float]
    wall_ms: float

    @property
    def total_ms(self) -> float:
        """Wall-clock GPU latency of the streamed pipeline.

        Returns:
            total_ms: End-to-end latency of this image in milliseconds.
        """
        return float(self.wall_ms)


class CudaEventTimer:
    """Record GPU elapsed time between two CUDA events.

    Args:
        device: Must be a CUDA device; CUDA events are not available otherwise.
    """

    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise RuntimeError("visualize.py 使用 CUDA Event 計時，需要 NVIDIA GPU。")
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)

    def measure(self, fn, *args, **kwargs) -> tuple[object, float]:
        """Run ``fn`` on the current CUDA stream and return GPU elapsed time.

        Args:
            fn: Callable launched onto the GPU stream.
            *args: Positional arguments forwarded to ``fn``.
            **kwargs: Keyword arguments forwarded to ``fn``.

        Returns:
            result: Return value of ``fn``.
            elapsed_ms: GPU time in milliseconds between the two CUDA events.
        """
        self._start.record()
        result = fn(*args, **kwargs)
        self._end.record()
        self._end.synchronize()
        return result, float(self._start.elapsed_time(self._end))


def configure_matplotlib() -> None:
    """Prefer a Traditional Chinese UI font when the OS provides one."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Microsoft YaHei",
        "Noto Sans CJK TC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.bbox"] = "tight"


class GpuResourceSampler:
    """Sample NVML power and SM utilization on a background thread."""

    def __init__(self) -> None:
        import pynvml

        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Begin sampling about every 20 ms."""
        self._samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                power_w = self._pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                util = float(self._pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
            except self._pynvml.NVMLError:
                break
            self._samples.append((util, power_w))
            self._stop.wait(0.02)

    def stop(self) -> list[tuple[float, float]]:
        """Stop sampling and return ``(gpu util percent, power watts)`` rows.

        Returns:
            samples: Readings taken since :meth:`start`.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return list(self._samples)


def _mean_pair(samples: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    """Average utilization and power.

    Args:
        samples: ``(gpu util percent, power watts)`` readings.

    Returns:
        util_pct: Mean SM utilization, or ``None`` when there are no samples.
        power_w: Mean board power, or ``None``.
    """
    if not samples:
        return None, None
    util = float(np.mean([item[0] for item in samples]))
    power = float(np.mean([item[1] for item in samples]))
    return util, power


def _sample_idle(seconds: float = 0.6) -> tuple[float | None, float | None]:
    """Read board power while the pipeline is not running.

    Args:
        seconds: How long to sample.

    Returns:
        util_pct: Mean idle SM utilization, or ``None`` if NVML is unavailable.
        power_w: Mean idle board power in watts, or ``None``.
    """
    try:
        sampler = GpuResourceSampler()
    except Exception:
        return None, None
    sampler.start()
    time.sleep(seconds)
    return _mean_pair(sampler.stop())


def _measure_one_image(
    hdr: torch.Tensor,
    model: YOLO,
) -> tuple[dict[str, float], float]:
    """Time the streamed pipeline for one GPU-resident HDR image.

    Args:
        hdr: HDR RGB tensor of shape (3, H, W) already on CUDA.
        model: YOLO semantic model on the same device.

    Returns:
        stages: Stage name to GPU latency in milliseconds.
        wall_ms: End-to-end wall-clock latency in milliseconds.
    """
    _output, stages, wall_ms = process_batch_profiled(hdr.unsqueeze(0), model)
    return stages, wall_ms


def warmup_pipeline(hdr: torch.Tensor, model: YOLO) -> None:
    """Run several untimed passes so GPU clocks, cuDNN autotune, and YOLO settle.

    One pass only compiles kernels. The first frames after that are still slower
    because clocks and algorithm selection have not converged, so those results
    are discarded.

    Args:
        hdr: Sample HDR tensor on CUDA, shape (3, H, W).
        model: YOLO model on CUDA.
    """
    print(f"Warmup {WARMUP_ITERS} 次 (不計入圖表)...")
    batch = hdr.unsqueeze(0)
    for _ in tqdm(range(WARMUP_ITERS), desc="Warmup"):
        process_batch_gpu(batch, model)
    torch.cuda.synchronize()


def summarize_resources(
    timings: list[ImageTiming],
    peaks_bytes: list[int],
    active_samples: list[tuple[float, float]],
    idle_power_w: float | None,
) -> dict[str, float | None]:
    """Turn per-image peaks and NVML samples into one average-per-image summary.

    Args:
        timings: Measured images. Wall-clock time is ``total_ms``.
        peaks_bytes: ``torch.cuda.max_memory_allocated`` after each image.
        active_samples: ``(gpu util percent, power watts)`` during the timed loop.
        idle_power_w: Board power sampled before the pipeline started.

    Returns:
        summary: Peak VRAM, utilization, power, and joules per image.
    """
    walls = np.array([item.total_ms for item in timings], dtype=np.float64)
    stage_sums = np.array([sum(item.stages.values()) for item in timings], dtype=np.float64)
    mean_wall_s = float(walls.mean()) / 1000.0 if len(walls) else 0.0
    util, power = _mean_pair(active_samples)
    energy = None if power is None else power * mean_wall_s
    energy_net = None
    if power is not None and idle_power_w is not None:
        energy_net = max(0.0, power - idle_power_w) * mean_wall_s
    peak_mb = None
    if peaks_bytes:
        peak_mb = float(np.mean(peaks_bytes)) / (1024.0 * 1024.0)
    overlap = stage_sums - walls
    return {
        "peak_vram_mb": None if peak_mb is None else round(peak_mb, 1),
        "gpu_util_pct": None if util is None else round(util, 1),
        "power_w": None if power is None else round(power, 1),
        "idle_power_w": None if idle_power_w is None else round(idle_power_w, 1),
        "energy_j": None if energy is None else round(energy, 3),
        "energy_j_net": None if energy_net is None else round(energy_net, 3),
        "overlap_p50_ms": round(float(np.percentile(overlap, 50)), 2) if len(overlap) else None,
    }


def collect_timings(
    image_paths: list[str],
    model: YOLO,
    device: torch.device,
) -> tuple[list[ImageTiming], dict[str, float | None]]:
    """Warm up, then measure the streamed pipeline and average hardware use.

    The whole subset stays on GPU. Load and upload happen once, outside the
    CUDA events, and the cache is not flushed between images. NVML samples
    cover only the timed loop.

    Args:
        image_paths: HDR file paths for this benchmark subset.
        model: YOLO model on CUDA.
        device: CUDA device.

    Returns:
        timings: Per-image stage and wall-clock latencies in milliseconds.
        resources: Average peak memory, utilization, power, and energy per image.
    """
    _idle_util, idle_power = _sample_idle()
    cpu_images, valid_paths = load_all_hdr_images(image_paths)
    if not cpu_images:
        return [], {}
    gpu_images = upload_to_gpu(cpu_images, device)
    del cpu_images
    warmup_pipeline(gpu_images[0], model)

    sampler: GpuResourceSampler | None
    try:
        sampler = GpuResourceSampler()
        sampler.start()
    except Exception:
        sampler = None

    timings: list[ImageTiming] = []
    peaks: list[int] = []
    for hdr, path in tqdm(
        list(zip(gpu_images, valid_paths)),
        desc="CUDA Event 計時",
    ):
        torch.cuda.reset_peak_memory_stats(device)
        stages, wall_ms = _measure_one_image(hdr, model)
        peaks.append(int(torch.cuda.max_memory_allocated(device)))
        timings.append(ImageTiming(name=os.path.basename(path), stages=stages, wall_ms=wall_ms))
    active = sampler.stop() if sampler is not None else []
    return timings, summarize_resources(timings, peaks, active, idle_power)


def _stage_samples(timings: list[ImageTiming], stage: str) -> np.ndarray:
    """Collect one stage's GPU latencies across images.

    Args:
        timings: Per-image measurements.
        stage: Stage name in ``STAGE_ORDER``.

    Returns:
        samples: 1-D array of milliseconds.
    """
    return np.array([item.stages[stage] for item in timings], dtype=np.float64)


def stage_percentile(timings: list[ImageTiming], q: float) -> dict[str, float]:
    """Percentile GPU latency of each stage, plus the full-pipeline ``e2e`` total.

    Args:
        timings: Per-image measurements.
        q: Percentile in [0, 100], for example 50 or 99.

    Returns:
        values: Mapping from ``e2e`` and each stage name to milliseconds.
    """
    totals = np.array([item.total_ms for item in timings], dtype=np.float64)
    values = {E2E_LABEL: float(np.percentile(totals, q))}
    for stage in STAGE_ORDER:
        values[stage] = float(np.percentile(_stage_samples(timings, stage), q))
    return values


def draw_realtime_line(ax: plt.Axes) -> None:
    """Draw the 30 ms real-time budget as a red dashed line.

    Args:
        ax: Matplotlib axes.
    """
    ax.axhline(
        REALTIME_MS,
        color="#DC2626",
        linestyle="--",
        linewidth=1.2,
        label="real-time (30 ms)",
        zorder=4,
    )


def _set_image_ticks(ax: plt.Axes, names: list[str], rotation: int) -> None:
    """Set x ticks for the per-image chart, thinning labels when n is large.

    Args:
        ax: Matplotlib axes.
        names: Image file names in plot order.
        rotation: Tick label rotation in degrees.
    """
    n = len(names)
    xs = np.arange(n)
    if n <= 40:
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=rotation, ha="right")
        return
    step = max(1, n // 20)
    tick_idx = list(range(0, n, step))
    if tick_idx[-1] != n - 1:
        tick_idx.append(n - 1)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([names[i] for i in tick_idx], rotation=90)


def plot_per_image_latency(ax: plt.Axes, timings: list[ImageTiming]) -> None:
    """Per-image GPU latency (x = image, y = latency).

    Fewer than 10 images: stacked bars by stage.
    10 or more images: scatter of total latency only.

    Args:
        ax: Matplotlib axes.
        timings: Per-image measurements.
    """
    n = len(timings)
    names = [item.name for item in timings]
    xs = np.arange(n)
    totals = np.array([item.total_ms for item in timings], dtype=np.float64)

    if n < BAR_IMAGE_LIMIT:
        bottom = np.zeros(n, dtype=np.float64)
        for stage in STAGE_ORDER:
            vals = _stage_samples(timings, stage)
            ax.bar(
                xs,
                vals,
                bottom=bottom,
                width=0.64,
                label=stage,
                color=STAGE_COLORS[stage],
                edgecolor="white",
                linewidth=0.3,
            )
            bottom += vals
        for x, total in zip(xs, totals):
            ax.annotate(
                f"{total:.1f}",
                xy=(x, total),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ncol = 3
    else:
        ax.scatter(xs, totals, s=22, c="#10B981", zorder=3, label="total")
        _set_image_ticks(ax, names, rotation=90)
        ncol = 1

    draw_realtime_line(ax)
    ax.legend(loc="upper right", ncol=ncol, fontsize=8, frameon=False)
    ax.set_title(f"每張圖的總處理時長 (n={n})")
    ax.set_xlabel("image")
    ax.set_ylabel("latency (ms)")
    data_max = float(totals.max()) if n else 1.0
    ax.set_ylim(0, max(data_max * 1.22, REALTIME_MS * 1.15))
    ax.set_xlim(-0.6, max(n - 0.4, 0.6))


def plot_stage_latency(ax: plt.Axes, timings: list[ImageTiming]) -> None:
    """Grouped P50 / P99 bars for the full pipeline and each stage.

    Args:
        ax: Matplotlib axes.
        timings: Per-image measurements.
    """
    labels = [E2E_LABEL, *STAGE_ORDER]
    p50 = stage_percentile(timings, 50)
    p99 = stage_percentile(timings, 99)
    p50_vals = [p50[label] for label in labels]
    p99_vals = [p99[label] for label in labels]

    x = np.arange(len(labels))
    width = 0.36
    bars_p50 = ax.bar(x - width / 2, p50_vals, width, label="P50", color="#3B82F6")
    bars_p99 = ax.bar(x + width / 2, p99_vals, width, label="P99", color="#F97316")

    ax.set_title("系統各階段演算法延遲（P50 / P99，整段為牆鐘）")
    ax.set_xlabel("stage")
    ax.set_ylabel("latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    draw_realtime_line(ax)
    ax.legend(frameon=False)
    ymax = max(p99_vals) if p99_vals else 1.0
    ax.set_ylim(0, max(ymax * 1.22, REALTIME_MS * 1.15))

    for bar, value in list(zip(bars_p50, p50_vals)) + list(zip(bars_p99, p99_vals)):
        ax.annotate(
            f"{value:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def save_charts(timings: list[ImageTiming], output_dir: str) -> str:
    """Draw stacked per-image bars and P50/P99 stage bars.

    Args:
        timings: Per-image CUDA-event measurements.
        output_dir: Directory for the figure file.

    Returns:
        output_path: Path of the saved PNG.
    """
    os.makedirs(output_dir, exist_ok=True)
    configure_matplotlib()

    fig, axes = plt.subplots(2, 1, figsize=(12, 10), constrained_layout=True)
    plot_per_image_latency(axes[0], timings)
    plot_stage_latency(axes[1], timings)

    output_path = os.path.join(output_dir, "gpu_pipeline_latency.png")
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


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
    return parser.parse_args()


def main() -> None:
    """Load images, measure GPU stages with CUDA events, and save charts."""
    args = parse_args()
    device = get_device()
    if device.type != "cuda":
        raise RuntimeError("visualize.py 需要 CUDA Event，目前裝置不是 NVIDIA GPU。")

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
    model = YOLO(YOLO_WEIGHTS)
    model.to(device)

    timings, resources = collect_timings(selected, model, device)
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
