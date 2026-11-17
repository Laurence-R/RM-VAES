"""JSON view of the LOD manifest for the comparison page (``web/src/App.jsx``)."""

from __future__ import annotations

from typing import Any

from rmvaes.paths import resolve_repo_path
from showcase.common.payload import chart_url, first_media, latency_panel, path_status, tally, timing_line
from showcase.lod.pairing import paired_image_count
from showcase.lod.sci_pp import WEIGHTS as SCI_WEIGHTS
from showcase.lod.settings import OURS_WEIGHTS, RGB_DARK_WEIGHTS, active_manifest, load_config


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


def _case(record: dict[str, Any]) -> dict[str, Any]:
    """Pack one comparison case for the flow diagram.

    Args:
        record: One manifest image.

    Returns:
        case: Media URLs, detection lists, and this image's preprocess line.
    """
    return {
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
        "cases": [_case(record) for record in document.get("images", [])],
    }
