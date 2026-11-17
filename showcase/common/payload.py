"""Helpers that turn manifest fields into the JSON the React pages render."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rmvaes.config import REALTIME_BUDGET_MS
from showcase.common.detection import map_class_name


def media_url(relative: str | None) -> str | None:
    """Turn a manifest-relative path into a media URL.

    Args:
        relative: Path stored in the manifest, or ``None``.

    Returns:
        url: ``/media/...``, or ``None`` when the field is empty.
    """
    if not relative:
        return None
    return "/media/" + str(relative).lstrip("/")


def first_media(record: dict[str, Any], *keys: str) -> str | None:
    """Return the first present image field as a media URL.

    Args:
        record: One manifest image.
        keys: Field names, preferred view first.

    Returns:
        url: First available image, or ``None``.
    """
    for key in keys:
        url = media_url(record.get(key))
        if url is not None:
            return url
    return None


def tally(boxes: list[dict[str, Any]] | None, map_names: bool = True) -> dict[str, Any]:
    """Count objects by class.

    Args:
        boxes: Ground truth or predictions. Missing becomes an empty list.
        map_names: Fold COCO names onto the LOD label set before counting.

    Returns:
        summary: Total and per-class counts, in first-seen order.
    """
    counts: dict[str, int] = {}
    items = list(boxes or [])
    for box in items:
        raw = str(box.get("cls", ""))
        name = map_class_name(raw) if map_names else raw
        counts[name] = counts.get(name, 0) + 1
    return {
        "total": len(items),
        "items": [{"name": name, "count": count} for name, count in counts.items()],
    }


def timing_line(milliseconds: Any) -> str:
    """Format one preprocess time and the FPS it implies.

    Args:
        milliseconds: Measured time for this image, or ``None``.

    Returns:
        text: Milliseconds and frames per second, or dashes.
    """
    try:
        value = float(milliseconds)
    except (TypeError, ValueError):
        return "處理時間：—　　FPS：—"
    if value <= 0:
        return "處理時間：—　　FPS：—"
    return f"處理時間：{value:.1f} ms　　FPS：{1000.0 / value:.1f}"


def chart_url(manifest_dir: Path, protocol: dict[str, Any]) -> str | None:
    """Point at the latency chart when this manifest has one.

    Args:
        manifest_dir: Directory that owns the manifest and the chart.
        protocol: Manifest protocol block.

    Returns:
        url: Media URL, or ``None`` when the file is absent.
    """
    name = (protocol.get("latency") or {}).get("chart")
    if not name:
        return None
    if not (manifest_dir / str(name)).is_file():
        return None
    return media_url(str(name))


def latency_panel(document: dict[str, Any], manifest_dir: Path) -> dict[str, Any] | None:
    """Pack preprocess timing for the compact page chart.

    Stage rows come from the manifest. Per-image samples come from each
    record's ``wall_ms``. The matplotlib figure stays available as ``chart``.

    Args:
        document: Parsed manifest.
        manifest_dir: Directory that owns the manifest and the chart.

    Returns:
        panel: Summary, stages, samples, and the original chart URL.
        ``None`` when this manifest has no timing at all.
    """
    protocol = document.get("protocol") or {}
    latency = protocol.get("latency") or {}
    samples: list[dict[str, Any]] = []
    for record in document.get("images") or []:
        wall = record.get("wall_ms")
        try:
            milliseconds = float(wall)
        except (TypeError, ValueError):
            continue
        if milliseconds <= 0:
            continue
        samples.append({"id": str(record.get("id", "")), "ms": round(milliseconds, 2)})
    stages: list[dict[str, Any]] = []
    for stage in latency.get("stages") or []:
        name = stage.get("name")
        try:
            stages.append(
                {
                    "name": str(name),
                    "p50Ms": round(float(stage["p50_ms"]), 2),
                    "p99Ms": round(float(stage["p99_ms"]), 2),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    p50 = latency.get("p50_ms")
    p99 = latency.get("p99_ms")
    if p50 is None and p99 is None and not samples and not stages:
        return None
    return {
        "n": latency.get("n") or len(samples),
        "p50Ms": p50,
        "p99Ms": p99,
        "budgetMs": REALTIME_BUDGET_MS,
        "stages": stages,
        "samples": samples,
        "chart": chart_url(manifest_dir, protocol),
    }


def path_status(path: Path) -> str:
    """Describe whether a configured path is present.

    Args:
        path: File or directory to check.

    Returns:
        status: ``已就緒`` or ``尚未放置``.
    """
    if path.exists():
        return "已就緒"
    return "尚未放置"
