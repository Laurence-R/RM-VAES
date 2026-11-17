"""Export a ROD application manifest.

Reads headerless RAW frames, chooses an 8, 16, or 24-bit full scale from each
frame, and writes two views of that frame: Linear TM alone, and RM-VAES.
The backend detector is the stock YOLO26l checkpoint, not a LOD fine-tune.
It draws boxes on both views at the configured confidence. Missing the RAW
folder, the dark-region segmenter, or that detector stops the export before
any manifest is written.

    uv run python showcase/export_rod.py --limit 1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from showcase.export_lod import _mask_display, _tensor_bgr, predictions_for
from showcase.lod_common import SEGMENTER_WEIGHTS, resolve_repo_path
from showcase.rod_io import RAW_HEIGHT, RAW_WIDTH, bit_depth_for_scale, list_rod_files, load_rod_frame

CONFIG_PATH = ROOT / "showcase" / "rod_config.json"
OUTPUT_DIR = ROOT / "showcase" / "rod_output"
OUTPUT_MANIFEST = OUTPUT_DIR / "manifest.json"
DEFAULT_LIMIT = 1
PAGE_VIEW_WIDTH = 1120
_JPEG_QUALITY = 90
_STAGE_LABELS = ("Linear TM", "YOLO26-SEM-DARK", "CLAHE", "Gaussian Blur", "Fusion", "Reinhard TM")
ProgressCallback = Callable[[int, int, str], None]


def load_rod_config() -> dict[str, Any]:
    """Load the ROD path config.

    Returns:
        config: Parsed ``rod_config.json``.

    Raises:
        FileNotFoundError: The config file is missing.
    """
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"缺少設定：{CONFIG_PATH}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def collect_problems(config: dict[str, Any]) -> list[str]:
    """Check the RAW folder, the dark-region segmenter, and the backend detector.

    Args:
        config: Parsed ``rod_config.json``.

    Returns:
        problems: Reasons to skip the export. Empty when those files exist.
    """
    problems: list[str] = []
    rod_images = resolve_repo_path(str(config["rod_images"]))
    if not rod_images.is_dir():
        problems.append(f"缺少資料夾：{rod_images}")
    if not SEGMENTER_WEIGHTS.is_file():
        problems.append(f"缺少暗區分割權重：{SEGMENTER_WEIGHTS}")
    weights_value = config.get("detector_weights")
    if not weights_value:
        problems.append("未設定 detector_weights")
    else:
        detector = resolve_repo_path(str(weights_value))
        if not detector.is_file():
            problems.append(f"缺少偵測權重：{detector}")
    return problems


def _report(on_progress: ProgressCallback | None, done: int, total: int, message: str) -> None:
    """Print a progress line and forward it to the page when a callback exists.

    Args:
        on_progress: Optional page callback.
        done: Steps finished so far.
        total: Steps in this run.
        message: Status text.
    """
    print(message, flush=True)
    if on_progress is not None:
        on_progress(done, total, message)


def _print_skip(problems: list[str]) -> None:
    """Print why the export stopped, without writing a manifest.

    Args:
        problems: Reasons collected before inference.
    """
    print("尚未匯出，頁面會繼續使用上次結果。")
    for problem in problems:
        print(problem)


def _percentile(values: list[float], fraction: float) -> float:
    """Return a linear-interpolated percentile.

    Args:
        values: Sample times in milliseconds.
        fraction: Position from ``0`` to ``1``.

    Returns:
        value: The percentile. ``0`` when ``values`` is empty.
    """
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _run_rmvaes(hdr: Any, segmenter: Any) -> tuple[Any, Any, Any, dict[str, float], float | None]:
    """Run RM-VAES once and keep the branch previews plus CUDA stage times.

    Args:
        hdr: HDR batch of shape ``(1, 3, H, W)`` on the segmenter's device.
        segmenter: Dark-region YOLO already on that device.

    Returns:
        result: Fused image, display CLAHE, dark mask, stage milliseconds, and
        the end-to-end wall time. Stage times are empty off CUDA.
    """
    import torch

    from main_gpu import _process_batch_cuda, process_batch_show

    with torch.inference_mode():
        if hdr.device.type == "cuda":
            fused, stages, wall_ms, shown = _process_batch_cuda(
                hdr, segmenter, profile=True, previews=True
            )
            clahe, mask = shown if shown is not None else (fused, fused[:, :1])
            return fused, clahe, mask, stages or {}, wall_ms
        fused, clahe, mask = process_batch_show(hdr, segmenter)
        return fused, clahe, mask, {}, None


def _save_pair(
    hdr: Any,
    segmenter: Any,
    image_dir: Path,
    stem: str,
) -> tuple[dict[str, str], dict[str, float], float | None]:
    """Write Linear TM, the two RM-VAES branches, and the fused result.

    Linear TM is applied to the same HDR tensor RM-VAES receives. It is not
    fed back into fusion. The original input shown on the page is this Linear
    preview, because the 24-bit RAW itself is not a viewable image.

    Args:
        hdr: HDR batch of shape ``(1, 3, H, W)`` on the segmenter's device.
        segmenter: Dark-region YOLO already on that device.
        image_dir: Destination directory.
        stem: File stem used in the output names.

    Returns:
        saved: Manifest paths, per-stage milliseconds, and the wall time.
    """
    import cv2
    import torch

    from tonemap_gpu import linear_tm_gpu

    with torch.inference_mode():
        linear = linear_tm_gpu(hdr, gamma=1.0)
    fused, clahe, mask, stages, wall_ms = _run_rmvaes(hdr, segmenter)
    files = {
        "linear_image": image_dir / f"{stem}_linear.png",
        "clahe_image": image_dir / f"{stem}_clahe.png",
        "mask_image": image_dir / f"{stem}_mask.png",
        "fused_image": image_dir / f"{stem}_rmvaes.png",
    }
    written = {
        "linear_image": _tensor_bgr(linear[0]),
        "clahe_image": _tensor_bgr(clahe[0]),
        "mask_image": _mask_display(mask[0]),
        "fused_image": _tensor_bgr(fused[0]),
    }
    for key, dest in files.items():
        cv2.imwrite(str(dest), written[key])
    names = {key: dest.relative_to(OUTPUT_DIR).as_posix() for key, dest in files.items()}
    return names, stages, wall_ms


def _write_page_view(source: Path, predictions: list[dict[str, Any]], dest: Path) -> None:
    """Resize one saved frame and burn its detector boxes into a page JPEG.

    The comparison column is 560 pixels wide. This file is twice that width, so
    the browser does not have to download the 2880-pixel frame on every click.

    Args:
        source: Full-size BGR PNG.
        predictions: Boxes in that PNG's pixel coordinates.
        dest: JPEG path to write.
    """
    import cv2

    from showcase.lod_app import class_color, paint_box

    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"無法讀取：{source}")
    height, width = bgr.shape[:2]
    view_height = max(1, int(round(height * (PAGE_VIEW_WIDTH / width))))
    view = cv2.resize(bgr, (PAGE_VIEW_WIDTH, view_height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    scale_x = PAGE_VIEW_WIDTH / width
    scale_y = view_height / height
    thickness = max(2, int(round(view_height / 420 * 2)))
    for box in predictions:
        x1, y1, x2, y2 = (float(value) for value in box["xyxy"])
        name = str(box["cls"])
        paint_box(
            rgb,
            [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
            f"{name} {float(box['conf']):.2f}",
            class_color(name),
            thickness,
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(dest),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY],
    )


def write_page_views(record: dict[str, Any]) -> dict[str, str]:
    """Write the two page JPEGs for one exported frame.

    Args:
        record: Manifest frame with the full images and their predictions.

    Returns:
        names: ``linear_view`` and ``fused_view`` paths relative to ``OUTPUT_DIR``.
            A side is omitted when its full image is missing.
    """
    sides = (
        ("linear_image", None, "hdr_view", "_hdr_view.jpg"),
        ("linear_image", None, "linear_view", "_linear_view.jpg"),
        ("linear_image", "pred_linear", "linear_det", "_linear_det.jpg"),
        ("clahe_image", None, "clahe_view", "_clahe_view.jpg"),
        ("mask_image", None, "mask_view", "_mask_view.jpg"),
        ("fused_image", None, "fused_view", "_fused_view.jpg"),
        ("fused_image", "pred_fused", "fused_det", "_rmvaes_det.jpg"),
    )
    written: dict[str, str] = {}
    for image_key, pred_key, out_key, suffix in sides:
        relative = record.get(image_key)
        if not relative:
            continue
        source = OUTPUT_DIR / str(relative)
        if not source.is_file():
            continue
        dest = OUTPUT_DIR / "images" / f"{record['id']}{suffix}"
        boxes = list(record.get(pred_key) or []) if pred_key else []
        _write_page_view(source, boxes, dest)
        written[out_key] = dest.relative_to(OUTPUT_DIR).as_posix()
    return written


def export_frames(
    paths: list[Path],
    skipped: list[str],
    config: dict[str, Any],
    limit: int,
    on_progress: ProgressCallback | None = None,
) -> None:
    """Run Linear TM and RM-VAES, detect both views, then write the manifest.

    The configured detector is the stock YOLO26 checkpoint. It sees the Linear
    TM image and the RM-VAES image separately, both at the display confidence.
    Class names stay as the checkpoint defines them.

    Args:
        paths: Usable RAW frames, already sorted. Only the first ``limit`` run.
        skipped: Wrong-sized files. Recorded in the manifest, not processed.
        config: Parsed config.
        limit: Maximum number of frames to run.
        on_progress: Optional callback for the application page.
    """
    from ultralytics import YOLO

    from main_gpu import get_device

    selected = paths[:limit]
    steps = len(selected)
    print(f"可用 {len(paths)} 張，依上限 {limit} 匯出前 {len(selected)} 張。")
    _report(on_progress, 0, steps, "載入模型")

    device = get_device()
    predict_device = "cpu" if device.type == "cpu" else str(device)
    segmenter = YOLO(str(SEGMENTER_WEIGHTS))
    segmenter.to(device)
    detector_file = resolve_repo_path(str(config["detector_weights"]))
    detector = YOLO(str(detector_file))
    conf = float(config.get("conf", 0.25))
    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda" and selected:
        from main_gpu import process_batch_gpu

        warm_hdr, _warm_scale = load_rod_frame(selected[0])
        process_batch_gpu(warm_hdr.unsqueeze(0).to(device), segmenter)

    records: list[dict[str, Any]] = []
    walls: list[float] = []
    stage_samples: dict[str, list[float]] = {label: [] for label in _STAGE_LABELS}
    for index, path in enumerate(selected, start=1):
        _report(on_progress, index - 1, steps, f"第 {index} / {len(selected)} 張 {path.stem}")
        hdr, scale = load_rod_frame(path)
        names, stages, wall_ms = _save_pair(hdr.unsqueeze(0).to(device), segmenter, image_dir, path.stem)
        linear_path = OUTPUT_DIR / names["linear_image"]
        fused_path = OUTPUT_DIR / names["fused_image"]
        record = {
            "id": path.stem,
            "size": [RAW_WIDTH, RAW_HEIGHT],
            "full_scale": scale,
            "bit_depth": bit_depth_for_scale(scale),
            **names,
            "pred_linear": predictions_for(
                detector, linear_path, conf, predict_device, map_names=False
            ),
            "pred_fused": predictions_for(
                detector, fused_path, conf, predict_device, map_names=False
            ),
        }
        if wall_ms is not None and wall_ms > 0:
            record["wall_ms"] = round(float(wall_ms), 2)
            walls.append(float(wall_ms))
        for label in _STAGE_LABELS:
            sample = stages.get(label)
            if sample is not None and float(sample) > 0:
                stage_samples[label].append(float(sample))
        record.update(write_page_views(record))
        records.append(record)

    write_manifest(
        records,
        config,
        available=len(paths),
        limit=limit,
        skipped=skipped,
        conf=conf,
        latency=_latency_block(walls, stage_samples),
    )
    print(f"已寫入 {OUTPUT_MANIFEST}")
    done_message = f"完成，共 {len(records)} 張"
    if skipped:
        done_message += f"（另有 {len(skipped)} 張尺寸不符已略過）"
    _report(on_progress, steps, steps, done_message)


def _latency_block(walls: list[float], stage_samples: dict[str, list[float]]) -> dict[str, Any] | None:
    """Summarize this run's preprocess times for the page chart.

    Args:
        walls: End-to-end RM-VAES times, one per frame.
        stage_samples: Per-stage times. Stages with no samples are omitted.

    Returns:
        latency: P50, P99, and stage rows, or ``None`` when nothing was timed.
    """
    if not walls:
        return None
    stages = [
        {
            "name": "RM-VAES",
            "p50_ms": round(_percentile(walls, 0.50), 2),
            "p99_ms": round(_percentile(walls, 0.99), 2),
        }
    ]
    for label in _STAGE_LABELS:
        samples = stage_samples.get(label) or []
        if not samples:
            continue
        stages.append(
            {
                "name": label,
                "p50_ms": round(_percentile(samples, 0.50), 2),
                "p99_ms": round(_percentile(samples, 0.99), 2),
            }
        )
    return {
        "n": len(walls),
        "p50_ms": stages[0]["p50_ms"],
        "p99_ms": stages[0]["p99_ms"],
        "stages": stages,
    }


def write_manifest(
    records: list[dict[str, Any]],
    config: dict[str, Any],
    available: int,
    limit: int,
    skipped: list[str],
    conf: float,
    latency: dict[str, Any] | None = None,
) -> None:
    """Write the application manifest.

    Args:
        records: One dict per exported frame.
        config: Parsed config. Stored so the page can show the paths.
        available: Usable frames on disk, before the limit.
        limit: Requested frame count.
        skipped: Wrong-sized files left out of this run.
        conf: Confidence threshold used for detection.
    """
    scales = sorted({int(record["full_scale"]) for record in records})
    document = {
        "protocol": {
            "source": "rod",
            "limit": limit,
            "available": available,
            "exported": len(records),
            "conf": conf,
            "width": RAW_WIDTH,
            "height": RAW_HEIGHT,
            "full_scale": scales[0] if len(scales) == 1 else scales,
            "bit_depth": bit_depth_for_scale(scales[0]) if len(scales) == 1 else None,
            "skipped": skipped,
            "rod_images": config.get("rod_images"),
            "detector_weights": config.get("detector_weights"),
            "detector": Path(str(config.get("detector_weights", ""))).name,
            "latency": latency,
        },
        "images": records,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MANIFEST.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")


def run(limit: int, on_progress: ProgressCallback | None = None) -> int:
    """Export when the RAW frames and weights are ready.

    Args:
        limit: Maximum number of frames to process.
        on_progress: Optional callback for the application page.

    Returns:
        code: ``0`` when the export is written or safely skipped, ``2`` for a bad limit.
    """
    if limit < 1:
        print("--limit 必須是正整數。")
        _report(on_progress, 0, 1, "張數必須是正整數。")
        return 2

    try:
        config = load_rod_config()
    except FileNotFoundError as exc:
        _print_skip([str(exc)])
        _report(on_progress, 0, 1, f"無法開始：{exc}")
        return 0

    problems = collect_problems(config)
    if problems:
        _print_skip(problems)
        _report(on_progress, 0, 1, "無法開始：" + "；".join(problems))
        return 0

    folder = resolve_repo_path(str(config["rod_images"]))
    paths, size_problems = list_rod_files(folder)
    if not paths:
        _print_skip(size_problems)
        _report(on_progress, 0, 1, "無法開始：" + "；".join(size_problems))
        return 0
    for problem in size_problems:
        print(problem)

    export_frames(paths, size_problems, config, limit, on_progress=on_progress)
    return 0


def main() -> None:
    """Parse arguments and exit with the export status."""
    parser = argparse.ArgumentParser(description="匯出 ROD 實際應用 manifest")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="最多匯出的 RAW 張數")
    args = parser.parse_args()
    sys.exit(run(args.limit))


if __name__ == "__main__":
    main()
