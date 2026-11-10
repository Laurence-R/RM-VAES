"""LOD test-set comparison page.

Opening the page shows the last manifest. Pressing 「開始測試」 runs the same
export as ``showcase/export_lod.py`` and refreshes the tables, chart, and images.
Run from the repository root:

    uv run python showcase/lod_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from showcase import export_lod
from showcase.export_lod import DEFAULT_LIMIT
from showcase.lod_common import (
    LEFT_TITLE,
    OURS_WEIGHTS,
    OUTPUT_DIR,
    RGB_DARK_WEIGHTS,
    RIGHT_TITLE,
    active_manifest,
    load_config,
    map_class_name,
    resolve_repo_path,
)

CLASS_COLORS = {
    "bicycle": (31, 119, 180),
    "bottle": (255, 127, 14),
    "bus": (44, 160, 44),
    "car": (214, 39, 40),
    "chair": (148, 103, 189),
    "dining table": (140, 86, 75),
    "diningtable": (140, 86, 75),
    "motorcycle": (227, 119, 194),
    "motorbike": (227, 119, 194),
    "tv": (23, 190, 207),
    "tvmonitor": (23, 190, 207),
}
FALLBACK_COLOR = (120, 120, 120)

FONT = cv2.FONT_HERSHEY_SIMPLEX
PLACEHOLDER_COLOR = (18, 32, 28)
THUMB_HEIGHT = 180
PAGE_VIEW_HEIGHT = 360
_JPEG_QUALITY = 90
ARROW_HTML = (
    '<div class="flow-arrow" aria-hidden="true">'
    '<svg viewBox="0 0 36 48" width="36" height="48">'
    '<path d="M18 2v28" stroke="#1e3a8a" stroke-width="6" stroke-linecap="round"/>'
    '<path d="M4 24h28L18 46Z" fill="#1e3a8a"/>'
    "</svg></div>"
)
STAGE_LABEL = "text-align:center;font-size:13px;font-weight:600;margin:0 0 2px"


def read_rgb(path: Path, boxes: list[dict[str, Any]]) -> np.ndarray:
    """Load an image as RGB uint8, or draw a dark stand-in when it is missing.

    Args:
        path: Image path from the manifest. May not exist for the fixture.
        boxes: Boxes used to size the stand-in canvas.

    Returns:
        image: RGB uint8 array.
    """
    if path.is_file():
        loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if loaded is not None:
            return to_rgb_uint8(loaded)
    return placeholder(boxes)


def to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV image to RGB uint8.

    Args:
        image: Array from ``cv2.imread``, any depth or channel count.

    Returns:
        rgb: RGB uint8 array of shape (H, W, 3).
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.dtype == np.uint16:
        image = (image.astype(np.uint32) * 255 // 65535).astype(np.uint8)
    elif np.issubdtype(image.dtype, np.floating):
        scaled = image * 255.0 if float(np.nanmax(image)) <= 1.0 else image
        image = np.clip(np.nan_to_num(scaled), 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    channels = image.shape[-1]
    if channels == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif channels == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image)


def placeholder(boxes: list[dict[str, Any]]) -> np.ndarray:
    """Draw a dark canvas large enough to contain the given boxes.

    Args:
        boxes: Annotation dicts with an ``xyxy`` list.

    Returns:
        canvas: RGB uint8 array.
    """
    width, height = 960, 540
    for box in boxes:
        xyxy = box.get("xyxy", [0, 0, 0, 0])
        width = max(width, int(xyxy[2]) + 40)
        height = max(height, int(xyxy[3]) + 40)
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = PLACEHOLDER_COLOR
    return canvas


def class_color(name: str) -> tuple[int, int, int]:
    """Return the RGB color assigned to a class name.

    Args:
        name: Class name from a label or a detector.

    Returns:
        color: RGB tuple. Unknown classes use a neutral gray.
    """
    mapped = map_class_name(name)
    return CLASS_COLORS.get(mapped, CLASS_COLORS.get(name, FALLBACK_COLOR))


def to_pixels(box: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Convert a normalized box into pixel coordinates for one image.

    Args:
        box: Box dict. ``xyxy`` is 0–1 when ``normalized`` is true.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        pixel_box: Copy whose ``xyxy`` is in pixels.
    """
    xyxy = [float(value) for value in box["xyxy"]]
    if box.get("normalized"):
        x1, y1, x2, y2 = xyxy
        xyxy = [x1 * width, y1 * height, x2 * width, y2 * height]
    return {**box, "xyxy": xyxy, "normalized": False}


def draw_boxes(
    image: np.ndarray,
    gt: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> np.ndarray:
    """Draw boxes in the color of their class.

    Ground truth and predictions of the same class share a color. Prediction
    labels include the confidence; ground-truth labels do not.

    Args:
        image: RGB uint8 image.
        gt: Ground-truth boxes with ``cls`` and ``xyxy``.
        predictions: Predicted boxes with ``cls``, ``conf``, and ``xyxy``.

    Returns:
        drawn: Copy of ``image`` with boxes and labels.
    """
    canvas = image.copy()
    thickness = max(2, int(round(canvas.shape[0] / 400)))
    for box in gt:
        name = map_class_name(str(box["cls"]))
        paint_box(canvas, box["xyxy"], name, class_color(name), thickness)
    for box in predictions:
        name = map_class_name(str(box["cls"]))
        label = f"{name} {float(box['conf']):.2f}"
        paint_box(canvas, box["xyxy"], label, class_color(name), thickness)
    return canvas


def paint_box(
    image: np.ndarray,
    xyxy: list[float],
    label: str,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Paint one labeled rectangle onto an RGB image.

    Args:
        image: RGB uint8 image, modified in place.
        xyxy: ``[x1, y1, x2, y2]`` in pixels.
        label: Text drawn above the rectangle.
        color: RGB color.
        thickness: Rectangle stroke width.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(round(float(value))) for value in xyxy)
    x1 = min(max(x1, 0), width - 1)
    x2 = min(max(x2, 0), width - 1)
    y1 = min(max(y1, 0), height - 1)
    y2 = min(max(y2, 0), height - 1)
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    cv2.rectangle(image, (left, top), (right, bottom), color, thickness)

    scale = max(0.5, thickness / 3)
    (text_width, text_height), baseline = cv2.getTextSize(label, FONT, scale, thickness)
    label_top = max(0, top - text_height - baseline - 4)
    cv2.rectangle(
        image,
        (left, label_top),
        (min(width - 1, left + text_width + 6), min(height - 1, label_top + text_height + baseline + 4)),
        color,
        -1,
    )
    cv2.putText(
        image,
        label,
        (left + 3, label_top + text_height + 1),
        FONT,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def count_line(title: str, boxes: list[dict[str, Any]]) -> str:
    """Summarize boxes as a class tally.

    Args:
        title: Caption prefix, such as ``GT`` or ``預測``.
        boxes: Boxes with a ``cls`` field.

    Returns:
        line: ``title`` plus the total and per-class counts.
    """
    tally: dict[str, int] = {}
    for box in boxes:
        name = str(box["cls"])
        tally[name] = tally.get(name, 0) + 1
    if not tally:
        detail = "無"
    else:
        detail = "、".join(f"{name} {count}" for name, count in sorted(tally.items()))
    return f"{title} {len(boxes)}（{detail}）"


def render_layer(
    record: dict[str, Any],
    side: str,
    manifest_dir: Path,
    layer: str,
) -> np.ndarray:
    """Render either the ground-truth row or the prediction row.

    Args:
        record: One entry from ``images``.
        side: ``left`` or ``right``.
        manifest_dir: Directory that relative image paths are based on.
        layer: ``gt`` draws labels only. ``pred`` draws detector boxes only.

    Returns:
        image: RGB uint8 image with one layer of boxes.
    """
    image_key = "left_image" if side == "left" else "right_image"
    pred_key = "pred_left" if side == "left" else "pred_right"
    gt = list(record.get("gt", []))
    predictions = list(record.get(pred_key, []))
    image = read_rgb(manifest_dir / str(record[image_key]), gt + predictions)
    height, width = image.shape[:2]
    gt = [to_pixels(box, width, height) for box in gt]
    predictions = [to_pixels(box, width, height) for box in predictions]
    if layer == "gt":
        return draw_boxes(image, gt, [])
    return draw_boxes(image, [], predictions)


def source_line(document: dict[str, Any]) -> str:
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


def path_panel(config: dict[str, Any]) -> str:
    """Render the sidebar text for the two configured paths.

    Args:
        config: Parsed ``lod_config.json``.

    Returns:
        markdown: Sidebar contents.
    """
    lod_images = resolve_repo_path(str(config["lod_images"]))
    weights = resolve_repo_path(str(config["detector_weights"]))
    return "\n".join(
        [
            "### 路徑",
            f"- lod_images：`{config['lod_images']}`",
            f"- 解析位置：`{lod_images}`",
            f"- ldr-dark：{path_status(lod_images / 'ldr-dark')}",
            f"- raw-dark：{path_status(lod_images / 'raw-dark')}",
            f"- detector_weights：`{config['detector_weights']}`",
            f"- {RGB_DARK_WEIGHTS}：{path_status(weights / RGB_DARK_WEIGHTS)}",
            f"- {OURS_WEIGHTS}：{path_status(weights / OURS_WEIGHTS)}",
        ]
    )


def format_percent(value: float | None) -> str:
    """Format a 0–1 score as a percentage.

    Args:
        value: Score in ``[0, 1]``, or ``None`` when it was not computed.

    Returns:
        text: One decimal percentage, or an em dash.
    """
    if value is None:
        return "—"
    return f"{float(value) * 100:.1f}%"


def format_delta(left: float | None, right: float | None) -> str:
    """Format ours minus rgb-dark in percentage points.

    Args:
        left: rgb-dark metric in ``[0, 1]``.
        right: ours metric in ``[0, 1]``.

    Returns:
        text: Signed one-decimal percentage-point difference, or an em dash.
    """
    if left is None or right is None:
        return "—"
    difference = (float(right) - float(left)) * 100.0
    sign = "+" if difference >= 0 else ""
    return f"{sign}{difference:.1f}%"


def read_chart(path: Path | None) -> np.ndarray | None:
    """Load the latency chart so a rewritten file still refreshes on screen.

    Args:
        path: PNG written by the latest export, or ``None``.

    Returns:
        image: RGB chart, or ``None`` when the file is missing.
    """
    if path is None or not path.is_file():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resource_cell(value: float | None, suffix: str, digits: int) -> str:
    """Format one hardware-usage number.

    Args:
        value: Measured average, or ``None`` when the sensor was unavailable.
        suffix: Unit appended after the number.
        digits: Digits after the decimal point.

    Returns:
        text: Formatted value, or an em dash.
    """
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}{suffix}"


def resource_panel(protocol: dict[str, Any]) -> str:
    """Build the peak-memory table for this preprocessing process.

    Args:
        protocol: Manifest protocol block.

    Returns:
        html: This process's peak GPU memory only.
    """
    latency = protocol.get("latency") or {}
    resources = latency.get("resources") or {}
    cell = "padding:6px 8px;border-bottom:1px solid #e5e7eb;white-space:nowrap"
    number = f"{cell};text-align:right;font-variant-numeric:tabular-nums"
    peak = _resource_cell(resources.get("peak_vram_mb"), " MB", 1)
    return f"""
    <h3 style="margin:0 0 8px">硬體資源</h3>
    <table style="border-collapse:collapse;font-size:15px">
      <thead>
        <tr>
          <th style="{cell};text-align:left">項目</th>
          <th style="{number}">本程式峰值</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td style="{cell}">峰值顯存</td>
          <td style="{number}">{peak}</td>
        </tr>
      </tbody>
    </table>
    """


def _score_cell(value: float | None, higher: bool, style: str) -> str:
    """Render one score, coloring it when it is the higher side.

    Args:
        value: Score in ``[0, 1]``, or ``None``.
        higher: Whether this side is strictly above the other.
        style: CSS shared by numeric cells.

    Returns:
        html: A table cell. The higher score is red.
    """
    text = format_percent(value)
    if higher:
        text = f'<span style="color:#DC2626;font-weight:600">{text}</span>'
    return f'<td style="{style}">{text}</td>'


def metrics_panel(protocol: dict[str, Any]) -> str:
    """Build the detector comparison table.

    Args:
        protocol: Manifest protocol block.

    Returns:
        html: Precision, recall, F1, and mAP. The higher value in each row is red.
    """
    rows = (
        ("Precision", "precision_left", "precision_right"),
        ("Recall", "recall_left", "recall_right"),
        ("F1", "f1_left", "f1_right"),
        ("mAP50", "map50_left", "map50_right"),
        ("mAP50-95", "map50_95_left", "map50_95_right"),
    )
    cell = "padding:6px 8px;border-bottom:1px solid #e5e7eb;white-space:nowrap"
    number = f"{cell};text-align:right;font-variant-numeric:tabular-nums"
    body = []
    for label, left_key, right_key in rows:
        left = protocol.get(left_key)
        right = protocol.get(right_key)
        left_higher = left is not None and right is not None and float(left) > float(right)
        right_higher = left is not None and right is not None and float(right) > float(left)
        body.append(
            "<tr>"
            f"<td style=\"{cell}\">{label}</td>"
            f"{_score_cell(left, left_higher, number)}"
            f"{_score_cell(right, right_higher, number)}"
            f"<td style=\"{number}\">{format_delta(left, right)}</td>"
            "</tr>"
        )
    return f"""
    <h3 style="margin:0 0 8px">測試表現</h3>
    <table style="border-collapse:collapse;font-size:15px">
      <thead>
        <tr>
          <th style="{cell};text-align:left">指標</th>
          <th style="{number}">rgb-dark</th>
          <th style="{number}">ours</th>
          <th style="{number}">差值</th>
        </tr>
      </thead>
      <tbody>
        {"".join(body)}
      </tbody>
    </table>
    """


class ShowcaseView:
    """Manifest currently shown on the comparison page."""

    def __init__(self) -> None:
        """Load whichever manifest the page should open with."""
        self.manifest_path = Path()
        self.document: dict[str, Any] = {}
        self.protocol: dict[str, Any] = {}
        self.images: list[dict[str, Any]] = []
        self.manifest_dir = Path()
        self.config: dict[str, Any] = {}
        self.conf: float = 0.25
        self.left_title = LEFT_TITLE
        self.right_title = RIGHT_TITLE
        self.chart_path: Path | None = None
        self.reload()

    def reload(self) -> None:
        """Read the exported manifest, or the fixture when none exists."""
        self.manifest_path, self.document = active_manifest()
        self.protocol = self.document["protocol"]
        self.images = list(self.document["images"])
        self.manifest_dir = self.manifest_path.parent
        self.config = load_config()
        self.conf = float(self.protocol.get("conf", self.config.get("conf", 0.25)))
        self.left_title = str(self.protocol.get("left_title", LEFT_TITLE))
        self.right_title = str(self.protocol.get("right_title", RIGHT_TITLE))
        latency = self.protocol.get("latency") or {}
        chart_name = latency.get("chart")
        chart_path = self.manifest_dir / str(chart_name) if chart_name else None
        if chart_path is not None and chart_path.is_file():
            self.chart_path = chart_path
        else:
            self.chart_path = None

    def ids(self) -> list[str]:
        """Return the case ids in manifest order.

        Returns:
            ids: One id per exported image.
        """
        return [str(record["id"]) for record in self.images]


class Shown(NamedTuple):
    """One case laid out as the before and after flow."""

    index: int
    left_in: str | np.ndarray
    left_det: str | np.ndarray
    left_stats: str
    hdr: str | np.ndarray
    clahe: str | np.ndarray
    mask: str | np.ndarray
    right_det: str | np.ndarray
    right_stats: str
    timing: str
    case_id: str


def missing_stage() -> np.ndarray:
    """Draw the stand-in used before CLAHE and the mask have been exported.

    Returns:
        image: Small RGB canvas telling the reader to start a test.
    """
    from PIL import Image, ImageDraw, ImageFont

    canvas = np.full((THUMB_HEIGHT, 280, 3), 244, dtype=np.uint8)
    image = Image.fromarray(canvas)
    font_path = Path(r"C:\Windows\Fonts\msjh.ttc")
    font = ImageFont.truetype(str(font_path), 18) if font_path.is_file() else ImageFont.load_default()
    ImageDraw.Draw(image).text((36, 58), "開始測試後顯示", fill=(90, 90, 90), font=font)
    return np.asarray(image)


def _class_counts(boxes: list[dict[str, Any]]) -> dict[str, int]:
    """Count boxes by LOD class name.

    Args:
        boxes: Ground-truth or prediction records.

    Returns:
        counts: Class name to number of boxes.
    """
    counts: dict[str, int] = {}
    for box in boxes:
        name = map_class_name(str(box.get("cls", "")))
        counts[name] = counts.get(name, 0) + 1
    return counts


def stats_html(gt: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> str:
    """Render the GT and prediction lists beside one detection image.

    Args:
        gt: Ground-truth boxes for this image.
        predictions: Boxes drawn on the detection image.

    Returns:
        html: Compact two-part list. Classes present on only one side show zero.
    """
    gt_counts = _class_counts(gt)
    pred_counts = _class_counts(predictions)
    names = list(dict.fromkeys([*gt_counts, *pred_counts]))

    def items(title: str, total: int, counts: dict[str, int]) -> str:
        rows = "".join(f"<li>{name} {counts.get(name, 0)}</li>" for name in names)
        return (
            f"<div style=\"font-weight:700;margin-top:4px\">{title}</div>"
            "<ul style=\"margin:2px 0 6px;padding-left:18px\">"
            f"<li>物件 {total}</li>{rows}</ul>"
        )

    return (
        '<div class="det-stats">'
        f"{items('GT', len(gt), gt_counts)}"
        f"{items('Predict', len(predictions), pred_counts)}"
        "</div>"
    )


def write_lod_page_views(
    record: dict[str, Any],
    manifest_dir: Path,
    raw_path: Path | None,
) -> dict[str, str]:
    """Write the small JPEGs the comparison page sends on each click.

    Each file is twice the 180-pixel thumbnail, so the picture stays sharp
    without shipping the full frame. Detection JPEGs already contain the boxes.

    Args:
        record: One manifest image, including predictions in source pixels.
        manifest_dir: Directory that owns ``images`` and the manifest.
        raw_path: HDR file for this case. Omitted views are left out.

    Returns:
        names: View keys to paths relative to ``manifest_dir``.
    """
    sides: tuple[tuple[str, str | None, str, str], ...] = (
        ("left_image", None, "left_in_view", "_left_in.jpg"),
        ("left_image", "pred_left", "left_det_view", "_left_det.jpg"),
        ("clahe_image", None, "clahe_view", "_clahe_view.jpg"),
        ("mask_image", None, "mask_view", "_mask_view.jpg"),
        ("right_image", "pred_right", "right_det_view", "_right_det.jpg"),
    )
    written: dict[str, str] = {}
    image_dir = manifest_dir / "images"
    for image_key, pred_key, out_key, suffix in sides:
        relative = record.get(image_key)
        if not relative:
            continue
        source = manifest_dir / str(relative)
        if not source.is_file():
            continue
        dest = image_dir / f"{record['id']}{suffix}"
        boxes = list(record.get(pred_key) or []) if pred_key else []
        _write_lod_view(source, boxes, dest)
        written[out_key] = dest.relative_to(manifest_dir).as_posix()
    if raw_path is not None and raw_path.is_file():
        dest = image_dir / f"{record['id']}_hdr_view.jpg"
        _write_lod_view(raw_path, [], dest)
        written["hdr_view"] = dest.relative_to(manifest_dir).as_posix()
    return written


def _write_lod_view(source: Path, predictions: list[dict[str, Any]], dest: Path) -> None:
    """Resize one image and, when predictions exist, burn in their boxes.

    Args:
        source: Full-size image. HDR files may be 16-bit.
        predictions: Boxes in that image's coordinates. Empty draws no boxes.
        dest: JPEG path to write.
    """
    loaded = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if loaded is None:
        raise ValueError(f"無法讀取：{source}")
    rgb = to_rgb_uint8(loaded)
    height, width = rgb.shape[:2]
    view_width = max(1, int(round(width * (PAGE_VIEW_HEIGHT / height))))
    view = cv2.resize(rgb, (view_width, PAGE_VIEW_HEIGHT), interpolation=cv2.INTER_AREA)
    scale_x = view_width / width
    scale_y = PAGE_VIEW_HEIGHT / height
    thickness = max(2, int(round(PAGE_VIEW_HEIGHT / THUMB_HEIGHT * 2)))
    for box in predictions:
        pixels = to_pixels(box, width, height)
        x1, y1, x2, y2 = (float(value) for value in pixels["xyxy"])
        name = map_class_name(str(box["cls"]))
        paint_box(
            view,
            [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
            f"{name} {float(box['conf']):.2f}",
            class_color(name),
            thickness,
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(dest),
        cv2.cvtColor(view, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY],
    )


def render_detection(record: dict[str, Any], side: str, manifest_dir: Path) -> np.ndarray:
    """Draw prediction boxes, including confidence, on one side's image.

    Args:
        record: One manifest image.
        side: ``left`` or ``right``.
        manifest_dir: Directory that relative image paths are based on.

    Returns:
        image: RGB uint8 detection view.
    """
    image_key = "left_image" if side == "left" else "right_image"
    pred_key = "pred_left" if side == "left" else "pred_right"
    image = read_rgb(manifest_dir / str(record[image_key]), [])
    height, width = image.shape[:2]
    predictions = [to_pixels(box, width, height) for box in record.get(pred_key, [])]
    return draw_boxes(image, [], predictions)


def stage_image(record: dict[str, Any], key: str, manifest_dir: Path) -> np.ndarray:
    """Load one saved branch preview, or the not-yet-exported stand-in.

    Args:
        record: One manifest image.
        key: ``clahe_image`` or ``mask_image``.
        manifest_dir: Directory that relative image paths are based on.

    Returns:
        image: RGB uint8 preview.
    """
    name = record.get(key)
    if not name:
        return missing_stage()
    path = manifest_dir / str(name)
    if not path.is_file():
        return missing_stage()
    return read_rgb(path, [])


def timing_text(record: dict[str, Any]) -> str:
    """Format this image's measured preprocess time and the FPS it implies.

    Args:
        record: One manifest image. ``wall_ms`` is absent until a new export.

    Returns:
        text: Milliseconds and frames per second, or a dash.
    """
    wall = record.get("wall_ms")
    if wall is None:
        return "處理時間：—　　FPS：—"
    milliseconds = float(wall)
    if milliseconds <= 0:
        return "處理時間：—　　FPS：—"
    return f"處理時間：{milliseconds:.1f} ms　　FPS：{1000.0 / milliseconds:.1f}"


def paired_image_count(config: dict[str, Any]) -> int:
    """Count LDR and RAW images that share a leading number.

    Args:
        config: Parsed ``lod_config.json``.

    Returns:
        count: Pairs the export can run. ``0`` when a folder is missing.
    """
    lod_images = resolve_repo_path(str(config["lod_images"]))
    ldr_dir = lod_images / "ldr-dark"
    raw_dir = lod_images / "raw-dark"
    if not ldr_dir.is_dir() or not raw_dir.is_dir():
        return 0
    pairs, _problems = export_lod.pair_folders(ldr_dir, raw_dir)
    return len(pairs)


def build_demo() -> gr.Blocks:
    """Build the comparison page.

    Returns:
        demo: Gradio blocks application.
    """
    view = ShowcaseView()
    available = paired_image_count(view.config)
    raw_limit = view.protocol.get("limit", DEFAULT_LIMIT)
    try:
        default_limit = max(1, int(raw_limit))
    except (TypeError, ValueError):
        default_limit = DEFAULT_LIMIT
    if available >= 1:
        default_limit = min(default_limit, available)

    def show(index: int) -> Shown:
        """Return the before and after flow for one manifest index.

        Args:
            index: Image index. Values outside the list wrap around.

        Returns:
            frame: Thumbnails, GT and prediction lists, and this image's time.
        """
        blank = placeholder([])
        if not view.images:
            empty = stats_html([], [])
            return Shown(0, blank, blank, empty, blank, blank, blank, blank, empty, "沒有影像", "")
        resolved = index % len(view.images)
        record = view.images[resolved]
        case_id = str(record["id"])
        gt = list(record.get("gt", []))

        def page_file(key: str) -> str | np.ndarray:
            """Return one prebuilt JPEG, or the stand-in when it is missing.

            Args:
                key: View key such as ``left_det_view``.

            Returns:
                image: File path Gradio can send directly, or a small canvas.
            """
            name = record.get(key)
            if not name:
                return missing_stage()
            path = view.manifest_dir / str(name)
            if not path.is_file():
                return missing_stage()
            return str(path)

        return Shown(
            resolved,
            page_file("left_in_view"),
            page_file("left_det_view"),
            stats_html(gt, list(record.get("pred_left", []))),
            page_file("hdr_view"),
            page_file("clahe_view"),
            page_file("mask_view"),
            page_file("right_det_view"),
            stats_html(gt, list(record.get("pred_right", []))),
            timing_text(record),
            case_id,
        )

    def intro_text() -> str:
        """Return the header sentence for the manifest now on screen.

        Returns:
            text: Pipeline description plus where the pictures came from.
        """
        return (
            "左側是夜間 LDR 加上以 rgb-dark 微調的權重；"
            "右側是 HDR 經過 RM-VAES，再加上以 ours 微調的權重。"
            f"信心閾值 {view.conf}（固定）。{source_line(view.document)}"
        )

    def idle_status() -> str:
        """Return the status shown before a run starts.

        Returns:
            text: Hint that the button starts a new export.
        """
        if available < 1:
            return "找不到可配對的影像，無法開始測試。"
        if view.protocol.get("source") == "fixture":
            return f"尚未計算。張數最多 {available}。設定後按「開始測試」。"
        return f"目前顯示上次結果。張數最多 {available}。按「開始測試」會重新計算。"

    def display_payload(index: int, status_text: str, button_interactive: bool) -> tuple[Any, ...]:
        """Pack every component the run button and the first paint share.

        Args:
            index: Manifest index to show.
            status_text: Line next to the start button.
            button_interactive: Whether 「開始測試」 accepts another click.

        Returns:
            payload: Status, header, tables, chart, the before/after flow,
            dropdown, index, and the button.
        """
        frame = show(index)
        return (
            status_text,
            intro_text(),
            metrics_panel(view.protocol),
            resource_panel(view.protocol),
            read_chart(view.chart_path),
            frame.left_in,
            frame.left_det,
            frame.left_stats,
            frame.hdr,
            frame.clahe,
            frame.mask,
            frame.right_det,
            frame.right_stats,
            frame.timing,
            gr.update(choices=view.ids(), value=frame.case_id or None),
            frame.index,
            gr.update(interactive=button_interactive),
        )

    initial = show(0)
    opened = display_payload(0, idle_status(), available >= 1)
    image_args = {
        "type": "numpy",
        "interactive": False,
        "height": THUMB_HEIGHT,
        "buttons": ["fullscreen"],
        "show_label": False,
    }

    def start_test(limit: float | None, progress: gr.Progress = gr.Progress()) -> tuple[Any, ...]:
        """Run the export for the requested number of pairs and refresh the page.

        Args:
            limit: Pair count from the number box.
            progress: Gradio progress bar. The framework supplies this.

        Returns:
            payload: Updated tables, chart, images, and a status line. The button
            is clickable again when this returns.
        """
        try:
            count = int(limit)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return display_payload(0, "張數必須是正整數。", True)
        if count < 1:
            return display_payload(0, "張數必須是正整數。", True)
        available_now = paired_image_count(view.config)
        if available_now < 1:
            return display_payload(0, "找不到可配對的影像，無法開始測試。", False)
        if count > available_now:
            return display_payload(0, f"張數不能超過掃描到的 {available_now} 張。", True)
        last = {"message": "完成"}

        def on_progress(done: int, total: int, message: str) -> None:
            last["message"] = message
            progress(0 if total <= 0 else done / total, desc=message)

        try:
            export_lod.run(count, on_progress=on_progress)
        except Exception as exc:
            return display_payload(0, f"執行失敗：{exc}", True)
        view.reload()
        return display_payload(0, last["message"], True)

    with gr.Blocks(title="LOD 測試集比較", fill_width=True) as demo:
        with gr.Column(elem_id="page-head"):
            gr.Markdown("# LOD 測試集比較")
            intro = gr.Markdown(opened[1])
            with gr.Row():
                limit_box = gr.Number(
                    value=default_limit if available >= 1 else 1,
                    elem_id="pair-count",
                    label="張數",
                    info=f"最多 {available} 張" if available >= 1 else "沒有可配對的影像",
                    precision=0,
                    minimum=1,
                    interactive=available >= 1,
                    scale=1,
                    min_width=140,
                )
                run_button = gr.Button("開始測試", variant="primary", scale=1, min_width=140)
                status = gr.Markdown(opened[0])
            with gr.Row(equal_height=False, elem_id="summary-row"):
                with gr.Column(scale=5, min_width=340):
                    metrics = gr.HTML(opened[2])
                with gr.Column(scale=3, min_width=160):
                    resource = gr.HTML(opened[3])
                with gr.Column(scale=6, min_width=260):
                    chart = gr.Image(
                        value=opened[4],
                        label="本次前處理各階段",
                        type="numpy",
                        interactive=False,
                        height=220,
                        buttons=["fullscreen"],
                    )
        gr.HTML('<h2 style="text-align:center;margin:8px 0 4px">視覺化比較</h2>')
        with gr.Row(equal_height=False, elem_id="compare-row"):
            with gr.Column(scale=1, min_width=320, elem_id="before-col"):
                gr.HTML('<h3 style="text-align:center;margin:0 0 6px">Before</h3>')
                gr.HTML(f'<div style="{STAGE_LABEL}">LDR Image Input</div>')
                left_input = gr.Image(value=initial.left_in, **image_args)
                gr.HTML(ARROW_HTML)
                with gr.Row(elem_id="left-det-row"):
                    with gr.Column(scale=2, min_width=120):
                        left_stats = gr.HTML(initial.left_stats)
                    with gr.Column(scale=5, min_width=180):
                        gr.HTML(f'<div style="{STAGE_LABEL}">Object Detection</div>')
                        left_det = gr.Image(value=initial.left_det, elem_id="left-det", **image_args)
            with gr.Column(scale=1, min_width=360, elem_id="after-col"):
                gr.HTML('<h3 style="text-align:center;margin:0 0 6px">After</h3>')
                gr.HTML(f'<div style="{STAGE_LABEL}">HDR RAW Image Input</div>')
                hdr_input = gr.Image(value=initial.hdr, **image_args)
                with gr.Row():
                    with gr.Column(min_width=140):
                        gr.HTML(f'<div style="{STAGE_LABEL}">I<sub>CLAHE</sub></div>')
                        clahe_view = gr.Image(value=initial.clahe, **image_args)
                    with gr.Column(min_width=140):
                        gr.HTML(f'<div style="{STAGE_LABEL}">Mask<sub>dark</sub></div>')
                        mask_view = gr.Image(value=initial.mask, **image_args)
                gr.HTML(ARROW_HTML)
                with gr.Row(elem_id="right-det-row"):
                    with gr.Column(scale=2, min_width=120):
                        right_stats = gr.HTML(initial.right_stats)
                    with gr.Column(scale=5, min_width=180):
                        gr.HTML(f'<div style="{STAGE_LABEL}">Object Detection</div>')
                        right_det = gr.Image(value=initial.right_det, elem_id="right-det", **image_args)
                timing = gr.Markdown(initial.timing)
        with gr.Column(elem_id="page-foot"):
            with gr.Row():
                prev_button = gr.Button("上一張")
                case = gr.Dropdown(choices=view.ids(), value=initial.case_id or None, label="案例")
                next_button = gr.Button("下一張")
            with gr.Accordion("資料路徑", open=False):
                gr.Markdown(path_panel(view.config))
        index = gr.State(initial.index)
        view_outputs = [
            index,
            left_input,
            left_det,
            left_stats,
            hdr_input,
            clahe_view,
            mask_view,
            right_det,
            right_stats,
            timing,
        ]
        run_outputs = [
            status,
            intro,
            metrics,
            resource,
            chart,
            left_input,
            left_det,
            left_stats,
            hdr_input,
            clahe_view,
            mask_view,
            right_det,
            right_stats,
            timing,
            case,
            index,
            run_button,
        ]

        def flow_values(frame: Shown, with_case: bool) -> tuple[Any, ...]:
            """Flatten one frame into the components the pager updates.

            Args:
                frame: Before and after thumbnails for one case.
                with_case: Include the dropdown value. The dropdown handler omits it.

            Returns:
                values: Index, images, lists, timing, and optionally the case id.
            """
            values: tuple[Any, ...] = (
                frame.index,
                frame.left_in,
                frame.left_det,
                frame.left_stats,
                frame.hdr,
                frame.clahe,
                frame.mask,
                frame.right_det,
                frame.right_stats,
                frame.timing,
            )
            if with_case:
                return (*values, frame.case_id)
            return values

        def show_previous(current: int) -> tuple[Any, ...]:
            """Move to the previous case.

            Args:
                current: Current manifest index.

            Returns:
                view: Updated flow and the case id.
            """
            return flow_values(show(current - 1), with_case=True)

        def show_next(current: int) -> tuple[Any, ...]:
            """Move to the next case.

            Args:
                current: Current manifest index.

            Returns:
                view: Updated flow and the case id.
            """
            return flow_values(show(current + 1), with_case=True)

        def show_case(case_id: str | None) -> tuple[Any, ...]:
            """Open the case selected in the dropdown.

            Args:
                case_id: Manifest image id.

            Returns:
                view: Updated flow, without writing the dropdown again.
            """
            ids = view.ids()
            selected = ids.index(case_id) if case_id in ids else 0
            return flow_values(show(selected), with_case=False)

        def clamp_limit(value: float | None) -> int:
            """Pull the number box back inside the scanned pair count.

            Args:
                value: Current contents of the number box.

            Returns:
                count: An integer from 1 through the number of pairs.
            """
            ceiling = available if available >= 1 else 1
            try:
                count = int(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return ceiling
            clamped = min(max(count, 1), ceiling)
            if isinstance(value, (int, float)) and int(value) == clamped and float(value) == clamped:
                return gr.update()
            return clamped

        def lock_run() -> tuple[Any, str]:
            """Disable the start button as soon as it is pressed.

            Returns:
                locked: A disabled button and a short waiting line.
            """
            return gr.update(interactive=False), "準備開始…"

        limit_box.change(clamp_limit, inputs=limit_box, outputs=limit_box)
        prev_button.click(show_previous, inputs=index, outputs=[*view_outputs, case], queue=False)
        next_button.click(show_next, inputs=index, outputs=[*view_outputs, case], queue=False)
        case.change(show_case, inputs=case, outputs=view_outputs, queue=False)
        run_button.click(lock_run, outputs=[run_button, status], queue=False).then(
            start_test,
            inputs=limit_box,
            outputs=run_outputs,
            concurrency_limit=1,
        )
    return demo


def pair_count_js(ceiling: int) -> str:
    """Return the page script that keeps the count field inside the scanned total.

    Args:
        ceiling: Number of paired images. The field cannot stay above this.

    Returns:
        script: JavaScript run once when the page loads.
    """
    return f"""
    () => {{
      const ceiling = {ceiling};
      const bind = () => {{
        const input = document.querySelector('#pair-count input');
        if (!input) return;
        input.max = String(ceiling);
        input.min = '1';
        if (input.dataset.bound) return;
        input.dataset.bound = '1';
        input.addEventListener('input', () => {{
          if (input.value === '') return;
          const value = Number(input.value);
          if (!Number.isFinite(value)) return;
          const next = Math.min(Math.max(Math.trunc(value), 1), ceiling);
          if (String(next) !== input.value) input.value = String(next);
        }});
      }};
      bind();
      setInterval(bind, 1000);
    }}
    """


def main() -> None:
    """Launch the comparison page."""
    ceiling = max(1, paired_image_count(load_config()))
    build_demo().launch(
        allowed_paths=[str(OUTPUT_DIR)],
        css=(
            ".gradio-container .main { max-width: 100% !important; }"
            "#page-head, #page-foot { max-width: 1080px !important; width: 100% !important; margin-left: auto !important; margin-right: auto !important; }"
            "#summary-row { flex-wrap: nowrap !important; align-items: flex-start !important; }"
            "#compare-row { flex-wrap: nowrap !important; align-items: stretch !important; justify-content: center !important; gap: 0 !important; }"
            "#compare-row > div { flex: 0 1 470px !important; max-width: 470px !important; }"
            "#before-col { border-right: 2px solid #94a3b8 !important; padding-right: 64px !important; }"
            "#after-col { padding-left: 64px !important; }"
            ".flow-arrow { display: flex; justify-content: center; margin: 8px 0; }"
            ".flow-arrow svg { display: block; }"
            "#left-det-row, #right-det-row { align-items: stretch !important; }"
            ".det-stats { height: 180px; overflow: auto; font-size: 13px; line-height: 1.35; }"
            "#compare-row .image-container, #compare-row .image-container > button { width: 100% !important; }"
            "#compare-row img { width: 100% !important; height: auto !important; max-height: 180px !important; object-fit: contain !important; }"
            "#left-det, #right-det { height: 180px !important; }"
            "#left-det .image-container, #right-det .image-container,"
            "#left-det img, #right-det img { height: 180px !important; max-height: 180px !important; "
            "object-fit: contain !important; }"
        ),
        js=pair_count_js(ceiling),
    )


if __name__ == "__main__":
    main()
