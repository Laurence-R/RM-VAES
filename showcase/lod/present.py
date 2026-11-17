"""JSON view of the LOD manifest for the comparison page (``web/src/App.jsx``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from rmvaes.config import REALTIME_BUDGET_MS
from rmvaes.paths import resolve_repo_path
from showcase.common.detection import map_class_name
from showcase.common.metrics import count_matches
from showcase.common.payload import (
    chart_url,
    first_media,
    latency_panel,
    media_url,
    path_status,
    tally,
    timing_line,
)
from showcase.lod.pairing import paired_image_count
from showcase.lod.sci_pp import WEIGHTS as SCI_WEIGHTS
from showcase.lod.settings import OURS_WEIGHTS, RGB_DARK_WEIGHTS, active_manifest, load_config

FEATURED_LIMIT = 12
FEATURED_MAX_OBJECTS = 10
SIDES = (("baseline", "left_image", "pred_left"), ("sci", "sci_image", "pred_sci"), ("ours", "right_image", "pred_right"))
"""``(payload key, full image field, prediction field)`` for the three flows."""


def _optional_float(value: Any) -> float | None:
    """Coerce a manifest number, treating missing and non-positive values as absent.

    Args:
        value: Raw protocol field.

    Returns:
        number: A positive float, or ``None``.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def _format_percent(value: Any) -> str:
    """Format a 0–1 score as a percentage.

    Args:
        value: Score in ``[0, 1]``, or missing.

    Returns:
        text: One decimal percentage, or an em dash.
    """
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number * 100:.1f}%"


def _format_delta(reference: Any, candidate: Any) -> str:
    """Format candidate minus reference in percentage points.

    Args:
        reference: SCI++ metric in ``[0, 1]``, or missing.
        candidate: Ours L-R metric in ``[0, 1]``, or missing.

    Returns:
        text: Signed one-decimal percentage-point difference, or an em dash.
    """
    if reference is None or candidate is None:
        return "—"
    difference = (float(candidate) - float(reference)) * 100.0
    sign = "+" if difference >= 0 else ""
    return f"{sign}{difference:.1f}%"


def _format_fps(value: float | None) -> str:
    """Format frames per second.

    Args:
        value: Frames per second, or ``None``.

    Returns:
        text: One decimal, or an em dash.
    """
    if value is None:
        return "—"
    return f"{float(value):.1f}"


def _fps_delta(reference: float | None, candidate: float | None) -> str:
    """Format Ours L-R FPS minus SCI++ FPS.

    Args:
        reference: SCI++ frames per second, or ``None``.
        candidate: Ours L-R frames per second, or ``None``.

    Returns:
        text: Signed one-decimal difference, or an em dash.
    """
    if reference is None or candidate is None:
        return "—"
    difference = float(candidate) - float(reference)
    sign = "+" if difference >= 0 else ""
    return f"{sign}{difference:.1f}"


def higher_flags(*values: float | None) -> list[bool]:
    """Mark the unique maximum in a row.

    Args:
        values: Scores for one metric. ``None`` means that method has no number.

    Returns:
        flags: One boolean per value. Ties and a row with a single number stay unmarked.
    """
    present = [(index, float(value)) for index, value in enumerate(values) if value is not None]
    flags = [False] * len(values)
    if len(present) < 2:
        return flags
    best = max(score for _index, score in present)
    winners = [index for index, score in present if score == best]
    if len(winners) == 1:
        flags[winners[0]] = True
    return flags


def _method_fps(protocol: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Read baseline, SCI++, and Ours L-R frames per second.

    Ours falls back to the median preprocess time. Baseline has no enhancement
    network, so that cell stays empty.

    Args:
        protocol: Manifest protocol block.

    Returns:
        fps: Baseline, SCI++, and Ours L-R, each or ``None``.
    """
    latency = protocol.get("latency") or {}
    ours = _optional_float(protocol.get("fps_ours"))
    if ours is None:
        milliseconds = _optional_float(latency.get("p50_ms"))
        if milliseconds is not None:
            ours = 1000.0 / milliseconds
    return (
        _optional_float(protocol.get("fps_baseline")),
        _optional_float(protocol.get("fps_sci")),
        ours,
    )


def metric_rows(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the comparison table as plain cells.

    Args:
        protocol: Manifest protocol block. SCI++ keys are optional.

    Returns:
        rows: Precision through FPS. ``higher`` marks the unique best method.
        The delta is Ours L-R minus SCI++.
    """
    specs = (
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1"),
        ("mAP50", "map50"),
        ("mAP50-95", "map50_95"),
    )
    rows: list[dict[str, Any]] = []
    for label, key in specs:
        baseline = protocol.get(f"{key}_left")
        sci = protocol.get(f"{key}_sci")
        ours = protocol.get(f"{key}_right")
        flags = higher_flags(
            None if baseline is None else float(baseline),
            None if sci is None else float(sci),
            None if ours is None else float(ours),
        )
        rows.append(
            {
                "label": label,
                "cells": [
                    {"text": _format_percent(baseline), "higher": flags[0]},
                    {"text": _format_percent(sci), "higher": flags[1]},
                    {"text": _format_percent(ours), "higher": flags[2]},
                ],
                "delta": _format_delta(sci, ours),
            }
        )
    baseline_fps, sci_fps, ours_fps = _method_fps(protocol)
    flags = higher_flags(baseline_fps, sci_fps, ours_fps)
    rows.append(
        {
            "label": "FPS",
            "cells": [
                {"text": _format_fps(baseline_fps), "higher": flags[0]},
                {"text": _format_fps(sci_fps), "higher": flags[1]},
                {"text": _format_fps(ours_fps), "higher": flags[2]},
            ],
            "delta": _fps_delta(sci_fps, ours_fps),
        }
    )
    return rows


def _stats(record: dict[str, Any], prediction_key: str) -> dict[str, Any]:
    """Pair ground truth with one detector's displayed boxes.

    Args:
        record: One manifest image.
        prediction_key: ``pred_left``, ``pred_sci``, or ``pred_right``.

    Returns:
        stats: ``gt`` and ``pred`` tallies. A missing prediction list counts as zero.
    """
    return {"gt": tally(record.get("gt")), "pred": tally(record.get(prediction_key))}


@lru_cache(maxsize=8192)
def _image_size_cached(path: str, mtime: float) -> tuple[int, int] | None:
    """Read width and height from the image header only."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except OSError:
        return None


def _image_size(path: Path) -> tuple[int, int] | None:
    """Return ``(width, height)`` of an image file, or ``None`` when it is missing."""
    if not path.is_file():
        return None
    return _image_size_cached(str(path), path.stat().st_mtime)


def _pixel_box(box: dict[str, Any], size: tuple[int, int]) -> dict[str, Any]:
    """Copy a box with ``xyxy`` in pixels of an image of ``size``."""
    x1, y1, x2, y2 = (float(value) for value in box["xyxy"])
    if box.get("normalized"):
        width, height = size
        x1, y1, x2, y2 = x1 * width, y1 * height, x2 * width, y2 * height
    out = {"cls": map_class_name(str(box.get("cls", ""))), "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]}
    if "conf" in box:
        out["conf"] = round(float(box["conf"]), 2)
    return out


def _views(record: dict[str, Any], manifest_dir: Path) -> tuple[dict[str, Any], dict[str, int]]:
    """Full-size images with their boxes, and how many ground-truth objects each flow found.

    The page draws the boxes itself, so the full-resolution image stays sharp
    on a projector. ``found`` uses the same matching as mAP50 (same class, IoU 0.5).

    Args:
        record: One manifest image.
        manifest_dir: Directory the image paths are relative to.

    Returns:
        views: Per flow ``{src, size, pred, gt}``; missing images are omitted.
        found: ``gt`` count plus matched objects per flow.
    """
    views: dict[str, Any] = {}
    found: dict[str, int] = {"gt": len(record.get("gt") or [])}
    for key, image_field, pred_field in SIDES:
        relative = record.get(image_field)
        size = _image_size(manifest_dir / str(relative)) if relative else None
        if size is None:
            continue
        gt = [_pixel_box(box, size) for box in record.get("gt") or []]
        pred = [_pixel_box(box, size) for box in record.get(pred_field) or []]
        views[key] = {"src": media_url(relative), "size": list(size), "pred": pred, "gt": gt}
        found[key] = count_matches(gt, pred)
    return views, found


def _featured(cases: list[dict[str, Any]]) -> list[int]:
    """Pick the cases where RM-VAES finds the most objects that the baseline missed.

    Scenes with at most :data:`FEATURED_MAX_OBJECTS` labeled objects come first,
    so the boxes stay readable on a projector; crowded scenes only fill the
    remaining slots.

    Args:
        cases: Packed cases with ``found``.

    Returns:
        indices: At most :data:`FEATURED_LIMIT` case indices, biggest gain first.
        Only cases where Ours finds strictly more than the baseline are listed.
    """
    gains = []
    for index, case in enumerate(cases):
        found = case.get("found") or {}
        if "ours" not in found or "baseline" not in found:
            continue
        gain = found["ours"] - found["baseline"]
        if gain > 0:
            crowded = found["gt"] > FEATURED_MAX_OBJECTS
            gains.append((crowded, -gain, found["baseline"], index))
    return [entry[-1] for entry in sorted(gains)[:FEATURED_LIMIT]]


def _headline(protocol: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Raw numbers for the summary cards (fractions in ``[0, 1]``, milliseconds).

    Args:
        protocol: Manifest protocol block.
        cases: Packed cases, used for the found-object totals.

    Returns:
        headline: Metrics per flow, latency, and found totals.
    """
    latency = protocol.get("latency") or {}
    metrics = {
        side: {name: protocol.get(f"{name}_{suffix}") for name in ("map50", "map50_95", "precision", "recall", "f1")}
        for side, suffix in (("baseline", "left"), ("sci", "sci"), ("ours", "right"))
    }
    _baseline_fps, sci_fps, ours_fps = _method_fps(protocol)
    totals = {key: sum((case.get("found") or {}).get(key, 0) for case in cases) for key in ("gt", "baseline", "sci", "ours")}
    return {
        "n": len(cases),
        "source": protocol.get("source"),
        "metrics": metrics,
        "p50Ms": latency.get("p50_ms"),
        "p99Ms": latency.get("p99_ms"),
        "budgetMs": REALTIME_BUDGET_MS,
        "fps": {"sci": sci_fps, "ours": ours_fps},
        "found": totals,
        "conf": protocol.get("conf"),
    }


def _case(record: dict[str, Any], manifest_dir: Path) -> dict[str, Any]:
    """Pack one comparison case for the page.

    Args:
        record: One manifest image.
        manifest_dir: Directory the image paths are relative to.

    Returns:
        case: Media URLs, full-size views with boxes, found counts, and timing.
    """
    views, found = _views(record, manifest_dir)
    return {
        "views": views,
        "found": found,
        "wallMs": record.get("wall_ms"),
        "id": str(record.get("id", "")),
        "hdr": first_media(record, "hdr_view"),
        "isp": first_media(record, "left_in_view", "left_image"),
        "sci": first_media(record, "sci_view", "sci_image"),
        "clahe": first_media(record, "clahe_view", "clahe_image"),
        "mask": first_media(record, "mask_view", "mask_image"),
        "output": first_media(record, "fused_view", "right_image"),
        "leftDet": first_media(record, "left_det_view", "left_image"),
        "sciDet": first_media(record, "sci_det_view", "sci_image"),
        "rightDet": first_media(record, "right_det_view", "right_image"),
        "leftStats": _stats(record, "pred_left"),
        "sciStats": _stats(record, "pred_sci"),
        "rightStats": _stats(record, "pred_right"),
        "timing": timing_line(record.get("wall_ms")),
        "sciTiming": timing_line(record.get("sci_ms")),
    }


def _path_rows(config: dict[str, Any]) -> list[dict[str, str]]:
    """List the folders and weights the export reads.

    Args:
        config: Parsed ``config.json``.

    Returns:
        rows: Label and a short status or path.
    """
    lod_images = resolve_repo_path(str(config["lod_images"]))
    weights = resolve_repo_path(str(config["detector_weights"]))
    return [
        {"label": "lod_images", "value": str(config["lod_images"])},
        {"label": "解析位置", "value": str(lod_images)},
        {"label": "ldr-dark", "value": path_status(lod_images / "ldr-dark")},
        {"label": "raw-dark", "value": path_status(lod_images / "raw-dark")},
        {"label": "detector_weights", "value": str(config["detector_weights"])},
        {"label": RGB_DARK_WEIGHTS, "value": path_status(weights / RGB_DARK_WEIGHTS)},
        {"label": OURS_WEIGHTS, "value": path_status(weights / OURS_WEIGHTS)},
        {"label": "SCI++ 權重", "value": f"{path_status(SCI_WEIGHTS)}　{SCI_WEIGHTS}"},
    ]


def _source_line(document: dict[str, Any]) -> str:
    """Describe whether the page is showing the fixture or an export.

    Args:
        document: Parsed manifest.

    Returns:
        text: One sentence for the page header.
    """
    protocol = document["protocol"]
    images = document["images"]
    if protocol.get("source") == "fixture":
        return f"畫面來源：內建範例 {len(images)} 張。測試集尚未匯出。"
    exported = protocol.get("exported_count", len(images))
    paired = protocol.get("paired_count")
    limit = protocol.get("limit")
    if paired is None:
        return f"畫面來源：匯出結果 {exported} 張。"
    return f"畫面來源：匯出結果 {exported} / 配對 {paired} 張（上限 {limit}）。"


def _idle_status(document: dict[str, Any], available: int) -> str:
    """Return the status shown before a run starts.

    Args:
        document: Parsed manifest.
        available: Number of pairs on disk.

    Returns:
        text: Hint that the button starts a new export.
    """
    if available < 1:
        return "找不到可配對的影像，無法開始測試。"
    protocol = document["protocol"]
    if protocol.get("source") == "fixture":
        return f"尚未計算。張數最多 {available}。設定後按「開始測試」。"
    return f"目前顯示上次結果。張數最多 {available}。按「開始測試」會重新計算。"


def build() -> dict[str, Any]:
    """Assemble the payload the comparison page renders.

    Returns:
        payload: Intro, metrics, cases, chart, and path notes.
        SCI++ cells stay dashes until a run writes those keys.
    """
    manifest_path, document = active_manifest()
    protocol = document["protocol"]
    config = load_config()
    available = paired_image_count(config)
    stored_limit = protocol.get("limit")
    try:
        limit = int(stored_limit) if stored_limit else min(available or 4, 4)
    except (TypeError, ValueError):
        limit = 4
    if limit < 1:
        limit = 1
    conf = protocol.get("conf", config.get("conf", 0.25))
    intro = (
        "三條流程都從 16-bit RAW 開始。"
        "baseline 經 ISP 後用 rgb-dark 微調權重偵測；"
        "SCI++ 用同一張 ISP 圖跑 TPAMI 2025 的單一 illumination block，偵測器仍是 rgb-dark；"
        "Ours L-R 走 RM-VAES，原始、CLAHE 增強與 Mask 送進 GASGB-Fusion 再輸出，偵測器用 ours 微調權重。"
        f"信心閾值 {conf}（固定）。指標是這次張數現算的結果。FPS 只算前處理，不含 YOLO。"
        f"{_source_line(document)}"
    )
    cases = [_case(record, manifest_path.parent) for record in document.get("images", [])]
    return {
        "ok": True,
        "status": _idle_status(document, available),
        "intro": intro,
        "limit": limit,
        "ceiling": max(available, 1),
        "available": available,
        "conf": conf,
        "metrics": metric_rows(protocol),
        "latency": latency_panel(document, manifest_path.parent),
        "chart": chart_url(manifest_path.parent, protocol),
        "paths": _path_rows(config),
        "headline": _headline(protocol, cases),
        "featured": _featured(cases),
        "cases": cases,
    }
