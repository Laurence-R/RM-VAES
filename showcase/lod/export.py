"""Export a LOD test-set manifest for the comparison page.

Pairs ``lod_images/ldr-dark`` with ``lod_images/raw-dark`` by leading number,
then runs three flows on every pair:

* Baseline: LDR → ``rgb-dark.pt``
* SCI++:    LDR → SCI++ (TPAMI 2025) → ``rgb-dark.pt``
* Ours L-R: HDR → RM-VAES → ``ours.pt``

Missing folders, weights, or unpaired files stop the export before any
manifest is written. The fixture is left untouched either way.

    uv run python -m showcase.lod.export --limit 4
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from rmvaes.paths import resolve_repo_path
from showcase.common.detection import map_class_name, predictions_for
from showcase.common.drawing import ViewSpec, write_view, write_views
from showcase.common.manifest import write_json
from showcase.common.metrics import MAP_NOTE, score_detector
from showcase.common.progress import FAILURE_PREFIX, ProgressCallback, print_skip, report
from showcase.lod.pairing import pair_folders, pair_key
from showcase.lod.sci_pp import WEIGHTS as SCI_WEIGHTS
from showcase.lod.settings import (
    DEFAULT_LIMIT,
    LEFT_TITLE,
    MAP_CONFIDENCE,
    NO_MAP_NOTE,
    OURS_WEIGHTS,
    OUTPUT_DIR,
    OUTPUT_MANIFEST,
    RGB_DARK_WEIGHTS,
    RIGHT_TITLE,
    SEGMENTER_WEIGHTS,
    load_config,
)

PAGE_VIEW_HEIGHT = 360
"""Page JPEG height: twice the 180-pixel thumbnail."""
PAGE_VIEW_THICKNESS = 4
SKIP_NOTE = "尚未匯出，頁面會繼續使用內建範例。"
VIEW_SPECS: tuple[ViewSpec, ...] = (
    ("left_image", None, "left_in_view", "_left_in.jpg"),
    ("left_image", "pred_left", "left_det_view", "_left_det.jpg"),
    ("clahe_image", None, "clahe_view", "_clahe_view.jpg"),
    ("mask_image", None, "mask_view", "_mask_view.jpg"),
    ("right_image", None, "fused_view", "_fused_view.jpg"),
    ("right_image", "pred_right", "right_det_view", "_right_det.jpg"),
    ("sci_image", None, "sci_view", "_sci_view.jpg"),
    ("sci_image", "pred_sci", "sci_det_view", "_sci_det.jpg"),
)


def collect_problems(config: dict[str, Any]) -> list[str]:
    """Check the configured folders and every weight the export loads.

    Args:
        config: Parsed ``config.json``.

    Returns:
        problems: Human-readable reasons to skip the export. Empty when ready.
    """
    problems: list[str] = []
    lod_images = resolve_repo_path(str(config["lod_images"]))
    weights = resolve_repo_path(str(config["detector_weights"]))
    for name in ("ldr-dark", "raw-dark"):
        path = lod_images / name
        if not path.is_dir():
            problems.append(f"缺少資料夾：{path}（{name}）")

    for filename in (RGB_DARK_WEIGHTS, OURS_WEIGHTS):
        path = weights / filename
        if not path.is_file():
            problems.append(f"缺少權重：{path}")

    if not SEGMENTER_WEIGHTS.is_file():
        problems.append(f"缺少暗區分割權重：{SEGMENTER_WEIGHTS}")
    if not SCI_WEIGHTS.is_file():
        problems.append(f"缺少 SCI++ 權重：{SCI_WEIGHTS}")
    return problems


def enhance_raw(raw_path: Path, segmenter: Any, device: Any) -> tuple[Any, Any, Any]:
    """Run RM-VAES on one HDR image and keep the two branch previews.

    Timing is a separate pass (:func:`write_latency_chart`). The CLAHE preview is
    tone-mapped for the page only. Fusion still uses the untone-mapped CLAHE tensor.

    Args:
        raw_path: Image under ``raw-dark``.
        segmenter: Dark-region YOLO already moved to ``device``.
        device: Torch device.

    Returns:
        images: Final BGR image, display-only CLAHE image, and the dark-mask image.

    Raises:
        RuntimeError: The HDR file could not be read as RGB.
    """
    import torch

    from rmvaes.io import load_hdr_image, mask_to_bgr, tensor_to_bgr
    from rmvaes.pipeline import process_batch

    hdr = load_hdr_image(str(raw_path))
    if hdr is None:
        raise RuntimeError(f"無法讀取 HDR：{raw_path}")
    batch = hdr.unsqueeze(0).to(device)
    with torch.inference_mode():
        result = process_batch(batch, segmenter, previews=True)
    return tensor_to_bgr(result.fused[0]), tensor_to_bgr(result.clahe[0]), mask_to_bgr(result.mask[0])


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


def write_latency_chart(raw_paths: list[Path], segmenter: Any, device: Any) -> dict[str, Any]:
    """Time RM-VAES stages and save the same figure ``scripts/benchmark.py`` writes.

    The two detectors must not be on the GPU during this pass. The benchmark
    warms up, then records each stage with CUDA events. Load and save stay
    outside those events.

    Args:
        raw_paths: HDR images in chart order.
        segmenter: Dark-region YOLO on ``device``.
        device: CUDA device.

    Returns:
        summary: Count, wall-clock P50 and P99, the chart file name, and per-image resource averages.

    Raises:
        RuntimeError: Timing was requested without a CUDA device.
    """
    import matplotlib

    matplotlib.use("Agg")
    from rmvaes.benchmark import E2E_LABEL, STAGE_ORDER, collect_timings, save_charts, stage_percentile

    if device.type != "cuda":
        raise RuntimeError("階段延遲圖使用 CUDA Event，需要 NVIDIA GPU。")
    timings, resources = collect_timings([str(path) for path in raw_paths], segmenter, device)
    chart_path = save_charts(timings, str(OUTPUT_DIR))
    p50 = stage_percentile(timings, 50)
    p99 = stage_percentile(timings, 99)
    per_image_ms = {
        pair_key(Path(timing.name)): round(float(timing.wall_ms), 2)
        for timing in timings
    }
    stages = [
        {
            "name": label,
            "p50_ms": round(float(p50[label]), 2),
            "p99_ms": round(float(p99[label]), 2),
        }
        for label in (E2E_LABEL, *STAGE_ORDER)
    ]
    return {
        "n": len(timings),
        "p50_ms": round(p50[E2E_LABEL], 2),
        "p99_ms": round(p99[E2E_LABEL], 2),
        "stages": stages,
        "chart": Path(chart_path).name,
        "resources": resources,
        "per_image_ms": per_image_ms,
    }


def write_page_views(record: dict[str, Any], raw_path: Path | None) -> dict[str, str]:
    """Write the small JPEGs the comparison page sends on each click.

    Args:
        record: One manifest image, including predictions in source pixels.
        raw_path: HDR file for this case, shown as the input view.

    Returns:
        names: View keys to paths relative to ``OUTPUT_DIR``.
    """
    view_args = {"height": PAGE_VIEW_HEIGHT, "thickness": PAGE_VIEW_THICKNESS}
    written = write_views(record, OUTPUT_DIR, VIEW_SPECS, **view_args)
    if raw_path is not None and raw_path.is_file():
        dest = OUTPUT_DIR / "images" / f"{record['id']}_hdr_view.jpg"
        write_view(raw_path, [], dest, **view_args)
        written["hdr_view"] = dest.relative_to(OUTPUT_DIR).as_posix()
    return written


def write_manifest(
    records: list[dict[str, Any]],
    config: dict[str, Any],
    paired_count: int,
    limit: int,
    left_scores: dict[str, float | None],
    right_scores: dict[str, float | None],
    sci_scores: dict[str, float | None],
    fps_sci: float | None,
    latency: dict[str, Any] | None,
) -> None:
    """Write the exported manifest after every pair succeeds.

    Args:
        records: Per-image records already rendered to ``OUTPUT_DIR``.
        config: Parsed config, used for the confidence threshold.
        paired_count: Number of pairs before ``--limit``.
        limit: Export cap.
        left_scores: rgb-dark metrics in ``[0, 1]``.
        right_scores: ours metrics in ``[0, 1]``.
        sci_scores: SCI++ metrics in ``[0, 1]``, from rgb-dark on the restored LDR.
        fps_sci: SCI++ enhancement frames per second, preprocess only.
        latency: This run's preprocessing summary, or ``None``.
    """
    view_keys = ("hdr_view", *(spec[2] for spec in VIEW_SPECS))
    public_records = []
    for record in records:
        public = {
            "id": record["id"],
            "left_image": record["left_image"],
            "right_image": record["right_image"],
            "clahe_image": record.get("clahe_image"),
            "mask_image": record.get("mask_image"),
            "sci_image": record.get("sci_image"),
            "wall_ms": record.get("wall_ms"),
            "sci_ms": record.get("sci_ms"),
            "gt": record["gt"],
            "pred_left": record["pred_left"],
            "pred_right": record["pred_right"],
            "pred_sci": record.get("pred_sci", []),
        }
        for key in view_keys:
            if record.get(key):
                public[key] = record[key]
        public_records.append(public)
    protocol: dict[str, Any] = {
        "dataset": "LOD 測試集",
        "source": "export",
        "left_title": LEFT_TITLE,
        "right_title": RIGHT_TITLE,
        "weights_left": RGB_DARK_WEIGHTS,
        "weights_right": OURS_WEIGHTS,
        "conf": float(config.get("conf", 0.25)),
    }
    for metric in ("map50", "map50_95", "precision", "recall", "f1"):
        protocol[f"{metric}_left"] = left_scores[metric]
        protocol[f"{metric}_right"] = right_scores[metric]
        protocol[f"{metric}_sci"] = sci_scores[metric]
    protocol.update(
        {
            "fps_sci": fps_sci,
            "latency": latency,
            "note": MAP_NOTE if left_scores["map50"] is not None else NO_MAP_NOTE,
            "exported_count": len(records),
            "paired_count": paired_count,
            "limit": limit,
        }
    )
    write_json(OUTPUT_MANIFEST, {"protocol": protocol, "images": public_records})


def export_pairs(
    pairs: list[tuple[str, Path, Path]],
    config: dict[str, Any],
    limit: int,
    on_progress: ProgressCallback | None = None,
) -> None:
    """Run baseline, SCI++, and Ours, then write images plus the manifest.

    Args:
        pairs: Every matched pair. Only the first ``limit`` are exported.
        config: Parsed config.
        limit: Maximum number of pairs to run.
        on_progress: Optional callback for the comparison page. The same message is always printed.
    """
    import cv2
    from ultralytics import YOLO

    from rmvaes.device import get_device
    from rmvaes.segmenter import load_segmenter
    from showcase.lod.sci_pp import enhance_bgr, frames_per_second, load_model, warmup, warmup_image

    weights = resolve_repo_path(str(config["detector_weights"]))
    selected = pairs[:limit]
    steps = len(selected) + 2
    print(f"配對 {len(pairs)} 張，依上限 {limit} 匯出前 {len(selected)} 張。")
    report(on_progress, 0, steps, "載入模型")

    device = get_device()
    predict_device = "cpu" if device.type == "cpu" else str(device)
    rgb_dark = YOLO(str(weights / RGB_DARK_WEIGHTS))
    ours = YOLO(str(weights / OURS_WEIGHTS))
    segmenter = load_segmenter(SEGMENTER_WEIGHTS)
    segmenter.to(device)
    sci_model = load_model(device)
    warmup(sci_model, device)
    conf = float(config.get("conf", 0.25))

    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    lod_images = resolve_repo_path(str(config["lod_images"]))
    label_dir = lod_images / "labels"
    class_names = load_class_names(lod_images / "data.yaml")
    records: list[dict[str, Any]] = []
    sci_times: list[float] = []
    missing_labels = 0
    for index, (stem, ldr_path, raw_path) in enumerate(selected, start=1):
        report(on_progress, index - 1, steps, f"第 {index} / {len(selected)} 張 {stem}")
        left_dest = image_dir / f"{stem}_ldr{ldr_path.suffix.lower()}"
        right_dest = image_dir / f"{stem}_rmvaes.png"
        sci_dest = image_dir / f"{stem}_sci.png"
        clahe_dest = image_dir / f"{stem}_clahe.png"
        mask_dest = image_dir / f"{stem}_mask.png"
        shutil.copyfile(ldr_path, left_dest)
        left_bgr = cv2.imread(str(left_dest), cv2.IMREAD_UNCHANGED)
        if left_bgr is None:
            raise RuntimeError(f"無法讀取 LDR：{left_dest}")
        if index == 1:
            warmup_image(sci_model, left_bgr, device)
        sci_bgr, sci_ms = enhance_bgr(sci_model, left_bgr, device)
        sci_times.append(sci_ms)
        right_bgr, clahe_bgr, mask_bgr = enhance_raw(raw_path, segmenter, device)
        cv2.imwrite(str(right_dest), right_bgr)
        cv2.imwrite(str(clahe_dest), clahe_bgr)
        cv2.imwrite(str(mask_dest), mask_bgr)
        cv2.imwrite(str(sci_dest), sci_bgr)
        label_path = label_dir / f"{stem}.txt"
        if not label_path.is_file():
            missing_labels += 1
        left_predictions = predictions_for(rgb_dark, left_dest, MAP_CONFIDENCE, predict_device)
        sci_predictions = predictions_for(rgb_dark, sci_dest, MAP_CONFIDENCE, predict_device)
        right_predictions = predictions_for(ours, right_dest, MAP_CONFIDENCE, predict_device)
        records.append(
            {
                "id": stem,
                "left_image": left_dest.relative_to(OUTPUT_DIR).as_posix(),
                "right_image": right_dest.relative_to(OUTPUT_DIR).as_posix(),
                "clahe_image": clahe_dest.relative_to(OUTPUT_DIR).as_posix(),
                "mask_image": mask_dest.relative_to(OUTPUT_DIR).as_posix(),
                "sci_image": sci_dest.relative_to(OUTPUT_DIR).as_posix(),
                "sci_ms": round(float(sci_ms), 2),
                "left_size": (int(left_bgr.shape[1]), int(left_bgr.shape[0])),
                "right_size": (int(right_bgr.shape[1]), int(right_bgr.shape[0])),
                "sci_size": (int(sci_bgr.shape[1]), int(sci_bgr.shape[0])),
                "gt": read_yolo_gt(label_path, class_names),
                "pred_left_scored": left_predictions,
                "pred_sci_scored": sci_predictions,
                "pred_right_scored": right_predictions,
                "pred_left": [box for box in left_predictions if box["conf"] >= conf],
                "pred_sci": [box for box in sci_predictions if box["conf"] >= conf],
                "pred_right": [box for box in right_predictions if box["conf"] >= conf],
            }
        )
    if missing_labels:
        print(f"有 {missing_labels} 張找不到對應的標註。")
    report(on_progress, len(selected), steps, "計算指標")
    left_scores = score_detector(records, "pred_left_scored", "left_size")
    sci_scores = score_detector(records, "pred_sci_scored", "sci_size")
    right_scores = score_detector(records, "pred_right_scored", "right_size")
    fps_sci = frames_per_second(sci_times)
    del rgb_dark, ours, sci_model
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()
    print("開始以 scripts/benchmark.py 的方式計時各階段。", flush=True)
    report(on_progress, len(selected) + 1, steps, "計時各階段")
    latency = write_latency_chart([raw_path for _stem, _ldr, raw_path in selected], segmenter, device)
    per_image_ms = latency.pop("per_image_ms", {})
    raw_for_id = {stem: raw_path for stem, _ldr_path, raw_path in selected}
    for record in records:
        record["wall_ms"] = per_image_ms.get(record["id"])
        record.update(write_page_views(record, raw_for_id.get(record["id"])))
    print(
        f"mAP50 {left_scores['map50']} / {sci_scores['map50']} / {right_scores['map50']}  "
        f"mAP50-95 {left_scores['map50_95']} / {sci_scores['map50_95']} / {right_scores['map50_95']}"
    )
    print(
        f"Precision {left_scores['precision']} / {sci_scores['precision']} / {right_scores['precision']}  "
        f"Recall {left_scores['recall']} / {sci_scores['recall']} / {right_scores['recall']}  "
        f"F1 {left_scores['f1']} / {sci_scores['f1']} / {right_scores['f1']}"
    )
    print(f"前處理 P50 {latency['p50_ms']} ms  P99 {latency['p99_ms']} ms  SCI++ FPS {fps_sci}")
    write_manifest(
        records,
        config,
        paired_count=len(pairs),
        limit=limit,
        left_scores=left_scores,
        right_scores=right_scores,
        sci_scores=sci_scores,
        fps_sci=fps_sci,
        latency=latency,
    )
    print(f"已寫入 {OUTPUT_MANIFEST}")
    report(on_progress, steps, steps, f"完成，共 {len(records)} 張")


def run(limit: int, on_progress: ProgressCallback | None = None) -> int:
    """Export when the test set and weights are ready.

    Args:
        limit: Maximum number of paired images to process.
        on_progress: Optional callback for the comparison page.

    Returns:
        code: ``0`` when the export is written or safely skipped, ``2`` for a bad limit.
    """
    if limit < 1:
        print("--limit 必須是正整數。")
        report(on_progress, 0, 1, "張數必須是正整數。")
        return 2

    config = load_config()
    problems = collect_problems(config)
    if problems:
        print_skip(problems, SKIP_NOTE)
        report(on_progress, 0, 1, f"{FAILURE_PREFIX}：" + "；".join(problems))
        return 0

    lod_images = resolve_repo_path(str(config["lod_images"]))
    pairs, pair_problems = pair_folders(lod_images / "ldr-dark", lod_images / "raw-dark")
    if pair_problems:
        print_skip(pair_problems, SKIP_NOTE)
        report(on_progress, 0, 1, f"{FAILURE_PREFIX}：" + "；".join(pair_problems))
        return 0

    export_pairs(pairs, config, limit, on_progress=on_progress)
    return 0


def main() -> None:
    """Parse arguments and exit with the export status."""
    parser = argparse.ArgumentParser(description="匯出 LOD 測試集比較 manifest")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="最多匯出的配對張數")
    args = parser.parse_args()
    sys.exit(run(args.limit))


if __name__ == "__main__":
    main()
