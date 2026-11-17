"""Export a ROD application manifest.

Reads headerless RAW frames, chooses an 8, 16, or 24-bit full scale from each
frame, and writes two views of that frame: Linear TM alone, and RM-VAES.
The backend detector is the stock YOLO26l checkpoint, not a LOD fine-tune.
It draws boxes on both views at the configured confidence. Missing the RAW
folder, the dark-region segmenter, or that detector stops the export before
any manifest is written.

    uv run python -m showcase.rod.export --limit 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from rmvaes.datasets.rod import RAW_HEIGHT, RAW_WIDTH, bit_depth_for_scale, list_rod_files, load_rod_frame
from rmvaes.paths import resolve_repo_path
from rmvaes.pipeline import STAGE_NAMES
from showcase.common.detection import predictions_for
from showcase.common.drawing import ViewSpec, write_views
from showcase.common.manifest import write_json
from showcase.common.metrics import percentile
from showcase.common.progress import FAILURE_PREFIX, ProgressCallback, print_skip, report
from showcase.rod.settings import DEFAULT_LIMIT, OUTPUT_DIR, OUTPUT_MANIFEST, SEGMENTER_WEIGHTS, load_rod_config

PAGE_VIEW_WIDTH = 1120
"""Page JPEG width: twice the 560-pixel comparison column."""
SKIP_NOTE = "尚未匯出，頁面會繼續使用上次結果。"
VIEW_SPECS: tuple[ViewSpec, ...] = (
    ("linear_image", None, "hdr_view", "_hdr_view.jpg"),
    ("linear_image", None, "linear_view", "_linear_view.jpg"),
    ("linear_image", "pred_linear", "linear_det", "_linear_det.jpg"),
    ("clahe_image", None, "clahe_view", "_clahe_view.jpg"),
    ("mask_image", None, "mask_view", "_mask_view.jpg"),
    ("fused_image", None, "fused_view", "_fused_view.jpg"),
    ("fused_image", "pred_fused", "fused_det", "_rmvaes_det.jpg"),
)


def collect_problems(config: dict[str, Any]) -> list[str]:
    """Check the RAW folder, the dark-region segmenter, and the backend detector.

    Args:
        config: Parsed ``config.json``.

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
        Stage times are empty off CUDA.
    """
    import cv2
    import torch

    from rmvaes.io import mask_to_bgr, tensor_to_bgr
    from rmvaes.pipeline import process_batch
    from rmvaes.tonemap import linear_tm_gpu

    with torch.inference_mode():
        linear = linear_tm_gpu(hdr, gamma=1.0)
        result = process_batch(hdr, segmenter, profile=True, previews=True)
    files = {
        "linear_image": image_dir / f"{stem}_linear.png",
        "clahe_image": image_dir / f"{stem}_clahe.png",
        "mask_image": image_dir / f"{stem}_mask.png",
        "fused_image": image_dir / f"{stem}_rmvaes.png",
    }
    written = {
        "linear_image": tensor_to_bgr(linear[0]),
        "clahe_image": tensor_to_bgr(result.clahe[0]),
        "mask_image": mask_to_bgr(result.mask[0]),
        "fused_image": tensor_to_bgr(result.fused[0]),
    }
    for key, dest in files.items():
        cv2.imwrite(str(dest), written[key])
    names = {key: dest.relative_to(OUTPUT_DIR).as_posix() for key, dest in files.items()}
    return names, result.stages, result.wall_ms


def write_page_views(record: dict[str, Any]) -> dict[str, str]:
    """Write the page JPEGs for one exported frame.

    Args:
        record: Manifest frame with the full images and their predictions.

    Returns:
        names: View keys to paths relative to ``OUTPUT_DIR``.
            A view is omitted when its full image is missing.
    """
    return write_views(record, OUTPUT_DIR, VIEW_SPECS, width=PAGE_VIEW_WIDTH, map_names=False)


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

    from rmvaes.device import get_device
    from rmvaes.pipeline import process_batch_gpu
    from rmvaes.segmenter import load_segmenter

    selected = paths[:limit]
    steps = len(selected)
    print(f"可用 {len(paths)} 張，依上限 {limit} 匯出前 {len(selected)} 張。")
    report(on_progress, 0, steps, "載入模型")

    device = get_device()
    predict_device = "cpu" if device.type == "cpu" else str(device)
    segmenter = load_segmenter(SEGMENTER_WEIGHTS)
    segmenter.to(device)
    detector_file = resolve_repo_path(str(config["detector_weights"]))
    detector = YOLO(str(detector_file))
    conf = float(config.get("conf", 0.25))
    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda" and selected:
        warm_hdr, _warm_scale = load_rod_frame(selected[0])
        process_batch_gpu(warm_hdr.unsqueeze(0).to(device), segmenter)

    records: list[dict[str, Any]] = []
    walls: list[float] = []
    stage_samples: dict[str, list[float]] = {label: [] for label in STAGE_NAMES}
    for index, path in enumerate(selected, start=1):
        report(on_progress, index - 1, steps, f"第 {index} / {len(selected)} 張 {path.stem}")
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
            "pred_linear": predictions_for(detector, linear_path, conf, predict_device, map_names=False),
            "pred_fused": predictions_for(detector, fused_path, conf, predict_device, map_names=False),
        }
        if wall_ms is not None and wall_ms > 0:
            record["wall_ms"] = round(float(wall_ms), 2)
            walls.append(float(wall_ms))
        for label in STAGE_NAMES:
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
    report(on_progress, steps, steps, done_message)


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
            "p50_ms": round(percentile(walls, 0.50), 2),
            "p99_ms": round(percentile(walls, 0.99), 2),
        }
    ]
    for label in STAGE_NAMES:
        samples = stage_samples.get(label) or []
        if not samples:
            continue
        stages.append(
            {
                "name": label,
                "p50_ms": round(percentile(samples, 0.50), 2),
                "p99_ms": round(percentile(samples, 0.99), 2),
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
        latency: Summary from :func:`_latency_block`, or ``None``.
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
    write_json(OUTPUT_MANIFEST, document)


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
        report(on_progress, 0, 1, "張數必須是正整數。")
        return 2

    try:
        config = load_rod_config()
    except FileNotFoundError as exc:
        print_skip([str(exc)], SKIP_NOTE)
        report(on_progress, 0, 1, f"{FAILURE_PREFIX}：{exc}")
        return 0

    problems = collect_problems(config)
    if problems:
        print_skip(problems, SKIP_NOTE)
        report(on_progress, 0, 1, f"{FAILURE_PREFIX}：" + "；".join(problems))
        return 0

    folder = resolve_repo_path(str(config["rod_images"]))
    paths, size_problems = list_rod_files(folder)
    if not paths:
        print_skip(size_problems, SKIP_NOTE)
        report(on_progress, 0, 1, f"{FAILURE_PREFIX}：" + "；".join(size_problems))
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
