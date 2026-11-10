"""ROD application page.

Opening the page shows the last manifest. Pressing 「開始處理」 runs the same
export as ``showcase/export_rod.py``. Each frame is shown twice: Linear TM on
the left, RM-VAES on the right. The page listens on port 7861.

    uv run python showcase/rod_app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from showcase import export_rod
from showcase.export_rod import DEFAULT_LIMIT, OUTPUT_DIR, OUTPUT_MANIFEST, write_page_views
from showcase.lod_common import SEGMENTER_WEIGHTS, load_document, resolve_repo_path
from showcase.rod_io import list_rod_files

IMAGE_HEIGHT = 420
PLAY_INTERVAL = 0.5
TITLE_STYLE = "text-align:center;font-size:28px;font-weight:500;margin:4px 0 14px"
SERVER_PORT = 7861


class Shown(NamedTuple):
    """One frame shown as Linear TM beside RM-VAES."""

    index: int
    linear: str | np.ndarray
    fused: str | np.ndarray
    case_id: str


class RodView:
    """Manifest currently shown on the application page."""

    def __init__(self) -> None:
        """Load the last export, or an empty document when none exists."""
        self.manifest_path = OUTPUT_MANIFEST
        self.document: dict[str, Any] = {}
        self.protocol: dict[str, Any] = {}
        self.images: list[dict[str, Any]] = []
        self.manifest_dir = OUTPUT_DIR
        self.config: dict[str, Any] = {}
        self.conf: float = 0.25
        self.reload()

    def reload(self) -> None:
        """Read the exported manifest again. A missing file leaves the page empty."""
        self.config = _load_config()
        self.conf = float(self.config.get("conf", 0.25))
        if OUTPUT_MANIFEST.is_file():
            self.document = load_document(OUTPUT_MANIFEST)
            self.protocol = dict(self.document.get("protocol") or {})
            self.images = list(self.document.get("images") or [])
            self.conf = float(self.protocol.get("conf", self.conf))
        else:
            self.document = {}
            self.protocol = {}
            self.images = []
        self.manifest_dir = OUTPUT_MANIFEST.parent

    def ids(self) -> list[str]:
        """Return the case ids in manifest order.

        Returns:
            ids: One id per exported frame.
        """
        return [str(record["id"]) for record in self.images]


def _load_config() -> dict[str, Any]:
    """Load the ROD config, or an empty dict when the file is missing.

    Returns:
        config: Parsed config. Empty when ``rod_config.json`` is absent.
    """
    try:
        return export_rod.load_rod_config()
    except FileNotFoundError:
        return {}


def usable_frame_count(config: dict[str, Any]) -> int:
    """Count RAW frames whose size matches the 24-bit ROD frame.

    Args:
        config: Parsed ``rod_config.json``.

    Returns:
        count: Frames the export can run. ``0`` when the folder or config is missing.
    """
    folder_value = config.get("rod_images")
    if not folder_value:
        return 0
    paths, _problems = list_rod_files(resolve_repo_path(str(folder_value)))
    return len(paths)


def stand_in() -> np.ndarray:
    """Draw the canvas shown before a frame has been exported.

    Returns:
        image: Small RGB canvas.
    """
    from PIL import Image, ImageDraw, ImageFont

    canvas = np.full((IMAGE_HEIGHT, 640, 3), 244, dtype=np.uint8)
    image = Image.fromarray(canvas)
    font_path = Path(r"C:\Windows\Fonts\msjh.ttc")
    font = ImageFont.truetype(str(font_path), 18) if font_path.is_file() else ImageFont.load_default()
    ImageDraw.Draw(image).text((210, 190), "開始處理後顯示", fill=(90, 90, 90), font=font)
    return np.asarray(image)


def stage_image(record: dict[str, Any], view_key: str, manifest_dir: Path) -> str | np.ndarray:
    """Return the page JPEG for one side.

    The JPEG already contains the detector boxes and is 1120 pixels wide.
    Gradio sends that file instead of re-encoding the 2880-pixel frame.

    Args:
        record: One manifest frame.
        view_key: ``linear_view`` or ``fused_view``.
        manifest_dir: Directory that relative image paths are based on.

    Returns:
        image: Path to the page JPEG, or the stand-in when it cannot be made.
    """
    name = record.get(view_key)
    if name:
        path = manifest_dir / str(name)
        if path.is_file():
            return str(path)
    written = write_page_views(record)
    record.update(written)
    name = record.get(view_key)
    if not name:
        return stand_in()
    path = manifest_dir / str(name)
    if not path.is_file():
        return stand_in()
    return str(path)


def path_panel(config: dict[str, Any]) -> str:
    """Describe the folders and weights this page uses.

    Args:
        config: Parsed ``rod_config.json``.

    Returns:
        markdown: Path list, including frames skipped for the wrong size.
    """
    folder_value = config.get("rod_images")
    folder = resolve_repo_path(str(folder_value)) if folder_value else Path("（未設定）")
    paths, problems = list_rod_files(folder) if folder_value else ([], ["未設定 rod_images"])
    weights_value = config.get("detector_weights")
    detector = resolve_repo_path(str(weights_value)) if weights_value else Path("（未設定）")
    lines = [
        f"- ROD 影像：{folder}（可用 {len(paths)} 張）",
        f"- 暗區分割：{SEGMENTER_WEIGHTS}",
        f"- 後端偵測：{detector}（左右相同，信心 {float(config.get('conf', 0.25)):.2f}）",
        f"- 輸出：{OUTPUT_DIR}",
    ]
    if problems and folder_value:
        lines.append("- 略過：" + "；".join(problems))
    return "\n".join(lines)


def build_demo() -> gr.Blocks:
    """Build the application page.

    Returns:
        demo: Gradio blocks application.
    """
    view = RodView()
    available = usable_frame_count(view.config)
    raw_limit = view.protocol.get("limit", available if available >= 1 else DEFAULT_LIMIT)
    try:
        default_limit = max(1, int(raw_limit))
    except (TypeError, ValueError):
        default_limit = DEFAULT_LIMIT
    if available >= 1:
        default_limit = min(default_limit, available)

    def show(index: int) -> Shown:
        """Return Linear TM and RM-VAES for one manifest index.

        Args:
            index: Frame index. Values outside the list wrap around.

        Returns:
            frame: The two images and the case id.
        """
        blank = stand_in()
        if not view.images:
            return Shown(0, blank, blank, "")
        resolved = index % len(view.images)
        record = view.images[resolved]
        return Shown(
            resolved,
            stage_image(record, "linear_view", view.manifest_dir),
            stage_image(record, "fused_view", view.manifest_dir),
            str(record["id"]),
        )

    def intro_text() -> str:
        """Return the header sentence for the manifest now on screen.

        Returns:
            text: What the two sides show, plus whether a previous result is up.
        """
        state = f"目前顯示上次結果，共 {len(view.images)} 張。" if view.images else "尚未計算。"
        detector_name = Path(str(view.protocol.get("detector") or view.config.get("detector_weights") or "")).name
        return (
            "左側是同一張 HDR 直接做 Linear TM；右側是 RM-VAES。"
            f"兩邊的框都是預設權重 {detector_name}，信心 {view.conf:.2f}。{state}"
        )

    def idle_status() -> str:
        """Return the status shown before a run starts.

        Returns:
            text: Hint that the button starts a new export.
        """
        if available < 1:
            return "找不到可用的 ROD 影像，無法開始處理。"
        if view.images:
            return f"目前顯示上次結果。張數最多 {available}。按「開始處理」會重新計算。"
        return f"尚未計算。張數最多 {available}。設定後按「開始處理」。"

    def display_payload(index: int, status_text: str, button_interactive: bool) -> tuple[Any, ...]:
        """Pack every component the run button and the first paint share.

        Args:
            index: Manifest index to show.
            status_text: Line next to the start button.
            button_interactive: Whether 「開始處理」 accepts another click.

        Returns:
            payload: Status, header, the pipeline flow, dropdown, index, and the button.
        """
        frame = show(index)
        return (
            status_text,
            intro_text(),
            frame.linear,
            frame.fused,
            gr.update(choices=view.ids(), value=frame.case_id or None),
            frame.index,
            gr.update(interactive=button_interactive),
            gr.update(interactive=bool(view.images)),
        )

    initial = show(0)
    opened = display_payload(0, idle_status(), available >= 1)
    image_args = {
        "type": "numpy",
        "interactive": False,
        "height": IMAGE_HEIGHT,
        "buttons": ["fullscreen"],
        "show_label": False,
    }

    def start_run(limit: float | None, progress: gr.Progress = gr.Progress()) -> tuple[Any, ...]:
        """Run the export for the requested number of frames and refresh the page.

        Args:
            limit: Frame count from the number box.
            progress: Gradio progress bar. The framework supplies this.

        Returns:
            payload: Updated images and a status line. The button is clickable
            again when this returns.
        """
        try:
            count = int(limit)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return display_payload(0, "張數必須是正整數。", True)
        if count < 1:
            return display_payload(0, "張數必須是正整數。", True)
        view.config = _load_config()
        available_now = usable_frame_count(view.config)
        if available_now < 1:
            return display_payload(0, "找不到可用的 ROD 影像，無法開始處理。", False)
        if count > available_now:
            return display_payload(0, f"張數不能超過掃描到的 {available_now} 張。", True)
        last = {"message": "完成"}

        def on_progress(done: int, total: int, message: str) -> None:
            last["message"] = message
            progress(0 if total <= 0 else done / total, desc=message)

        try:
            export_rod.run(count, on_progress=on_progress)
        except Exception as exc:
            return display_payload(0, f"執行失敗：{exc}", True)
        view.reload()
        return display_payload(0, last["message"], True)

    with gr.Blocks(title="ROD 實際應用", fill_width=True) as demo:
        with gr.Column(elem_id="page-head"):
            gr.Markdown("# ROD 實際應用")
            intro = gr.Markdown(opened[1])
            with gr.Row():
                limit_box = gr.Number(
                    value=default_limit,
                    elem_id="rod-count",
                    label="張數",
                    info=f"最多 {available} 張" if available >= 1 else "沒有可用的影像",
                    precision=0,
                    minimum=1,
                    interactive=available >= 1,
                    scale=1,
                    min_width=140,
                )
                with gr.Column(scale=1, min_width=160, elem_id="run-col"):
                    run_button = gr.Button("開始處理", variant="primary")
                    play_button = gr.Button("開始展示", interactive=bool(view.images))
                status = gr.Markdown(opened[0])
        with gr.Row(equal_height=False, elem_id="compare-row"):
            with gr.Column(elem_id="without-col"):
                gr.HTML(f'<div style="{TITLE_STYLE}">without RM-VAES</div>')
                linear_view = gr.Image(value=initial.linear, **image_args)
            with gr.Column(elem_id="with-col"):
                gr.HTML(f'<div style="{TITLE_STYLE}">with RM-VAES</div>')
                fused_view = gr.Image(value=initial.fused, **image_args)
        with gr.Column(elem_id="page-foot"):
            with gr.Row():
                prev_button = gr.Button("上一張")
                case = gr.Dropdown(choices=view.ids(), value=initial.case_id or None, label="案例")
                next_button = gr.Button("下一張")
            with gr.Accordion("資料路徑", open=False):
                gr.Markdown(path_panel(view.config))
        index = gr.State(initial.index)
        view_outputs = [index, linear_view, fused_view]
        run_outputs = [status, intro, linear_view, fused_view, case, index, run_button, play_button]
        play_outputs = [
            status,
            intro,
            linear_view,
            fused_view,
            case,
            index,
            run_button,
            play_button,
            prev_button,
            next_button,
        ]

        def flow_values(frame: Shown, with_case: bool) -> tuple[Any, ...]:
            """Flatten one frame into the components the pager updates.

            Args:
                frame: Pipeline thumbnails for one case.
                with_case: Include the dropdown value. The dropdown handler omits it.

            Returns:
                values: Index, images, list, timing, and optionally the case id.
            """
            values: tuple[Any, ...] = (frame.index, frame.linear, frame.fused)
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
            """Jump to the case selected in the dropdown.

            Args:
                case_id: Manifest id.

            Returns:
                view: Updated flow without writing the dropdown again.
            """
            ids = view.ids()
            if case_id in ids:
                return flow_values(show(ids.index(str(case_id))), with_case=False)
            return flow_values(show(0), with_case=False)

        def clamp_limit(value: float | None) -> Any:
            """Keep the number box inside the number of usable frames.

            Args:
                value: Current number-box value.

            Returns:
                update: A clamped integer, or no change when it is already in range.
            """
            ceiling = max(1, usable_frame_count(_load_config()))
            try:
                count = int(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return ceiling
            clamped = min(max(count, 1), ceiling)
            if isinstance(value, (int, float)) and int(value) == clamped and float(value) == clamped:
                return gr.update()
            return clamped

        def play_once():
            """Show each exported frame once, from the first through the last.

            Yields:
                frame: The two images, the case id, and whether the controls
                accept another click. The last frame leaves the controls on.
            """
            total = len(view.images)
            can_run = usable_frame_count(view.config) >= 1
            if total < 1:
                frame = show(0)
                yield (
                    "還沒有可展示的結果。",
                    intro_text(),
                    frame.linear,
                    frame.fused,
                    gr.update(value=None),
                    frame.index,
                    gr.update(interactive=can_run),
                    gr.update(interactive=False),
                    gr.update(interactive=True),
                    gr.update(interactive=True),
                )
                return
            for number in range(total):
                frame = show(number)
                last = number == total - 1
                status_text = (
                    f"展示完成，共 {total} 張。"
                    if last
                    else f"展示 {number + 1} / {total}　{frame.case_id}"
                )
                yield (
                    status_text,
                    intro_text(),
                    frame.linear,
                    frame.fused,
                    gr.update(choices=view.ids(), value=frame.case_id, interactive=last),
                    frame.index,
                    gr.update(interactive=last and can_run),
                    gr.update(interactive=last),
                    gr.update(interactive=last),
                    gr.update(interactive=last),
                )
                if not last:
                    time.sleep(PLAY_INTERVAL)

        def lock_run() -> tuple[Any, Any, str]:
            """Disable processing and playback as soon as processing starts.

            Returns:
                locked: Disabled buttons and a short waiting line.
            """
            return gr.update(interactive=False), gr.update(interactive=False), "準備開始…"

        limit_box.change(clamp_limit, inputs=limit_box, outputs=limit_box)
        prev_button.click(show_previous, inputs=index, outputs=[*view_outputs, case], queue=False)
        next_button.click(show_next, inputs=index, outputs=[*view_outputs, case], queue=False)
        case.change(show_case, inputs=case, outputs=view_outputs, queue=False)
        play_button.click(
            play_once,
            outputs=play_outputs,
            concurrency_limit=1,
            show_progress="hidden",
        )
        run_button.click(lock_run, outputs=[run_button, play_button, status], queue=False).then(
            start_run,
            inputs=limit_box,
            outputs=run_outputs,
            concurrency_limit=1,
        )
    return demo


def count_js(ceiling: int) -> str:
    """Return the page script that keeps the count field inside the scanned total.

    Args:
        ceiling: Number of usable RAW frames. The field cannot stay above this.

    Returns:
        script: JavaScript run once when the page loads.
    """
    return f"""
    () => {{
      const ceiling = {ceiling};
      const bind = () => {{
        const input = document.querySelector('#rod-count input');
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
    """Launch the application page on port 7861."""
    ceiling = max(1, usable_frame_count(_load_config()))
    build_demo().launch(
        server_port=SERVER_PORT,
        allowed_paths=[str(OUTPUT_DIR)],
        css=(
            ".gradio-container .main { max-width: 100% !important; }"
            "#page-head, #page-foot { max-width: 1080px !important; width: 100% !important; "
            "margin-left: auto !important; margin-right: auto !important; }"
            "#compare-row { flex-wrap: nowrap !important; align-items: stretch !important; "
            "justify-content: center !important; gap: 0 !important; }"
            "#compare-row > div { flex: 1 1 420px !important; max-width: 560px !important; }"
            "#without-col { border-right: 2px solid #111827 !important; padding-right: 40px !important; }"
            "#with-col { padding-left: 40px !important; }"
            "#compare-row .image-container, #compare-row .image-container > button { width: 100% !important; }"
            "#compare-row img { width: 100% !important; height: auto !important; "
            "max-height: 420px !important; object-fit: contain !important; }"
            "#run-col { gap: 8px !important; }"
            "#run-col button { width: 100% !important; }"
        ),
        js=count_js(ceiling),
    )


if __name__ == "__main__":
    main()
