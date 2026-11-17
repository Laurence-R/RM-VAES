"""JSON view of the ROD manifest for the application page (``web/src/rod.jsx``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rmvaes.config import REALTIME_BUDGET_MS
from rmvaes.datasets.rod import list_rod_files
from rmvaes.paths import resolve_repo_path
from showcase.common.manifest import load_json
from showcase.common.payload import first_media, latency_panel, tally, timing_line
from showcase.rod.settings import OUTPUT_DIR, OUTPUT_MANIFEST, SEGMENTER_WEIGHTS, load_rod_config

INTRO_EMPTY = (
    "左右都從同一張 HDR 輸入。左側經 ISP 後給 YOLO26l；"
    "右側走 RM-VAES，再把原始、CLAHE 增強與 Mask 送進 GASGB-Fusion。"
)


def _usable_count(config: dict[str, Any]) -> int:
    """Count RAW frames the export can run.

    Args:
        config: Parsed ``config.json``.

    Returns:
        count: Frames with the expected size. ``0`` when the folder is missing.
    """
    folder_value = config.get("rod_images")
    if not folder_value:
        return 0
    paths, _problems = list_rod_files(resolve_repo_path(str(folder_value)))
    return len(paths)


def _paths(config: dict[str, Any]) -> list[dict[str, str]]:
    """List the folders and weights this page reads.

    Args:
        config: Parsed config. Missing keys are reported as unset.

    Returns:
        rows: Label and value pairs for the collapsed footer.
    """
    folder_value = config.get("rod_images")
    folder = resolve_repo_path(str(folder_value)) if folder_value else Path("（未設定）")
    paths, problems = list_rod_files(folder) if folder_value else ([], ["未設定 rod_images"])
    weights_value = config.get("detector_weights")
    detector = resolve_repo_path(str(weights_value)) if weights_value else Path("（未設定）")
    rows = [
        {"label": "ROD 影像", "value": f"{folder}（可用 {len(paths)} 張）"},
        {"label": "暗區分割", "value": str(SEGMENTER_WEIGHTS)},
        {"label": "後端偵測", "value": str(detector)},
        {"label": "輸出", "value": str(OUTPUT_DIR)},
    ]
    if problems and folder_value:
        rows.append({"label": "略過", "value": "；".join(problems)})
    return rows


def _case(record: dict[str, Any]) -> dict[str, Any]:
    """Pack one frame for the two-column flow.

    Args:
        record: One manifest frame.

    Returns:
        case: Media URLs, detection tallies, and this frame's preprocess line.
    """
    return {
        "id": str(record.get("id", "")),
        "hdr": first_media(record, "hdr_view", "linear_view", "linear_image"),
        "linear": first_media(record, "linear_view", "linear_image"),
        "clahe": first_media(record, "clahe_view", "clahe_image"),
        "mask": first_media(record, "mask_view", "mask_image"),
        "output": first_media(record, "fused_view", "fused_image"),
        "linearDet": first_media(record, "linear_det", "linear_view"),
        "fusedDet": first_media(record, "fused_det", "fused_view"),
        "linearStats": tally(record.get("pred_linear"), map_names=False),
        "fusedStats": tally(record.get("pred_fused"), map_names=False),
        "timing": timing_line(record.get("wall_ms")),
        "wallMs": record.get("wall_ms"),
    }


FEATURED_LIMIT = 12


def _featured(cases: list[dict[str, Any]]) -> list[int]:
    """Frames where RM-VAES lets the detector see the most extra objects.

    Args:
        cases: Packed frames.

    Returns:
        indices: At most :data:`FEATURED_LIMIT` frame indices, biggest gain first.
    """
    gains = []
    for index, case in enumerate(cases):
        gain = case["fusedStats"]["total"] - case["linearStats"]["total"]
        if gain > 0:
            gains.append((-gain, index))
    return [index for _gain, index in sorted(gains)[:FEATURED_LIMIT]]


def _headline(protocol: dict[str, Any], cases: list[dict[str, Any]], detector: str) -> dict[str, Any]:
    """Raw numbers for the summary cards.

    ROD has no labels, so the comparison is detections per frame, not accuracy.

    Args:
        protocol: Manifest protocol block.
        cases: Packed frames.
        detector: Detector file name.

    Returns:
        headline: Frame count, detection totals, frames with more detections, latency.
    """
    latency = protocol.get("latency") or {}
    linear = sum(case["linearStats"]["total"] for case in cases)
    fused = sum(case["fusedStats"]["total"] for case in cases)
    return {
        "n": len(cases),
        "linearTotal": linear,
        "fusedTotal": fused,
        "moreFrames": sum(case["fusedStats"]["total"] > case["linearStats"]["total"] for case in cases),
        "fewerFrames": sum(case["fusedStats"]["total"] < case["linearStats"]["total"] for case in cases),
        "p50Ms": latency.get("p50_ms"),
        "p99Ms": latency.get("p99_ms"),
        "budgetMs": REALTIME_BUDGET_MS,
        "width": protocol.get("width"),
        "height": protocol.get("height"),
        "detector": detector,
        "conf": protocol.get("conf"),
    }


def _empty(config: dict[str, Any], available: int, status: str) -> dict[str, Any]:
    """Return a page payload before any frame has been exported.

    Args:
        config: Parsed config.
        available: Usable frames on disk.
        status: Line next to the start button.

    Returns:
        payload: Empty cases and the path notes.
    """
    return {
        "ok": True,
        "status": status,
        "intro": INTRO_EMPTY,
        "limit": 1,
        "ceiling": max(available, 1),
        "available": available,
        "conf": float(config.get("conf", 0.25)),
        "latency": None,
        "paths": _paths(config),
        "headline": None,
        "featured": [],
        "cases": [],
    }


def build() -> dict[str, Any]:
    """Assemble the payload the ROD page renders.

    Returns:
        payload: Intro, frames, preprocess timing, and path notes.
        An empty export leaves the flow blank and keeps the start button usable.
    """
    try:
        config = load_rod_config()
    except FileNotFoundError:
        config = {}
    available = _usable_count(config)
    if not OUTPUT_MANIFEST.is_file():
        status = (
            "找不到可用的 ROD 影像，無法開始處理。"
            if available < 1
            else f"尚未計算。張數最多 {available}。設定後按「開始處理」。"
        )
        return _empty(config, available, status)
    document = load_json(OUTPUT_MANIFEST)
    protocol = document.get("protocol") or {}
    images = list(document.get("images") or [])
    detector = Path(str(protocol.get("detector") or config.get("detector_weights") or "")).name
    conf = protocol.get("conf", config.get("conf", 0.25))
    if images:
        status = f"目前顯示上次結果。張數最多 {available or len(images)}。按「開始處理」會重新計算。"
    elif available < 1:
        status = "找不到可用的 ROD 影像，無法開始處理。"
    else:
        status = f"尚未計算。張數最多 {available}。設定後按「開始處理」。"
    stored_limit = protocol.get("limit")
    try:
        limit = int(stored_limit) if stored_limit else min(available or 1, 1)
    except (TypeError, ValueError):
        limit = 1
    cases = [_case(record) for record in images]
    return {
        "headline": _headline(protocol, cases, detector),
        "featured": _featured(cases),
        "ok": True,
        "status": status,
        "intro": (
            "左右都從同一張 HDR 輸入。左側經 ISP 後給 YOLO26l。"
            "右側 with RM-VAES 把原始、CLAHE 增強與 Mask 送進 GASGB-Fusion，再輸出。"
            f"兩邊的框都是預設權重 {detector}，信心 {conf}。"
        ),
        "limit": max(1, limit),
        "ceiling": max(available, len(images), 1),
        "available": available,
        "conf": conf,
        "latency": latency_panel(document, OUTPUT_MANIFEST.parent),
        "paths": _paths(config),
        "cases": cases,
    }
