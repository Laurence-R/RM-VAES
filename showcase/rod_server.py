"""FastAPI page for the ROD application.

Serves the Vite build, the manifest images, and a run that calls the same
export as ``showcase/export_rod.py``.
"""

from __future__ import annotations

import sys
import threading
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from showcase.export_rod import OUTPUT_DIR, run
from showcase.present_rod import build

DIST = ROOT / "showcase" / "web" / "dist"
_run_lock = threading.Lock()
_state_lock = threading.Lock()
_state: dict[str, Any] = {
    "running": False,
    "ok": True,
    "done": 0,
    "total": 0,
    "message": "",
}

app = FastAPI(title="ROD application")


class RunBody(BaseModel):
    """How many RAW frames the next export should keep."""

    limit: int = Field(default=1, ge=1)


def _progress_snapshot() -> dict[str, Any]:
    """Copy the in-memory run status.

    Returns:
        state: Whether a run is active, how far it is, and the latest line.
    """
    with _state_lock:
        return dict(_state)


def _mark_progress(done: int, total: int, message: str) -> None:
    """Store one export callback for the progress poll.

    Args:
        done: Steps finished so far.
        total: Step count for this run.
        message: Short description of the current step.
    """
    with _state_lock:
        _state["done"] = done
        _state["total"] = total
        _state["message"] = message
        if message.startswith("無法開始") or "張數必須" in message:
            _state["ok"] = False


@app.get("/api/showcase")
def showcase() -> dict[str, Any]:
    """Return the manifest the page should paint.

    Returns:
        payload: Frames, timing, and the idle status line.
    """
    payload = build()
    progress = _progress_snapshot()
    if progress["running"] and progress["message"]:
        payload["status"] = progress["message"]
    return payload


@app.get("/api/progress")
def progress() -> dict[str, Any]:
    """Return the export line the start button is waiting on.

    Returns:
        state: Running flag, step counts, and the latest message.
    """
    return _progress_snapshot()


@app.post("/api/run")
def run_export(body: RunBody) -> dict[str, Any]:
    """Re-export the requested number of frames and return the new page payload.

    Args:
        body: Frame limit.

    Returns:
        payload: The manifest after the run.

    Raises:
        HTTPException: Another run is already going, or the export raised.
    """
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="已有處理在跑")
    try:
        with _state_lock:
            _state.update(running=True, ok=True, done=0, total=0, message="載入模型")
        code = run(body.limit, on_progress=_mark_progress)
        payload = build()
        with _state_lock:
            if code != 0:
                _state["ok"] = False
            _state["running"] = False
            payload["ok"] = bool(_state["ok"])
            if _state["message"]:
                payload["status"] = _state["message"]
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        message = f"處理中斷：{exc}"
        with _state_lock:
            _state["running"] = False
            _state["ok"] = False
            _state["message"] = message
        raise HTTPException(status_code=500, detail=message) from exc
    finally:
        with _state_lock:
            _state["running"] = False
        _run_lock.release()


@app.get("/media/{file_path:path}")
def media(file_path: str) -> FileResponse:
    """Serve one image from the ROD output directory.

    Args:
        file_path: Path relative to ``showcase/rod_output``.

    Returns:
        file: The requested image.

    Raises:
        HTTPException: The path escapes the output directory or does not exist.
    """
    root = OUTPUT_DIR.resolve()
    target = (root / file_path).resolve()
    if target != root and root not in target.parents:
        raise HTTPException(status_code=404, detail="找不到檔案")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="找不到檔案")
    return FileResponse(target)


@app.get("/", response_model=None)
def index() -> FileResponse | HTMLResponse:
    """Serve the built ROD page.

    Returns:
        page: ``rod.html`` from the Vite build, or a short note when it is missing.
    """
    page = DIST / "rod.html"
    if page.is_file():
        return FileResponse(page)
    return HTMLResponse("前端尚未建置。請在 showcase/web 執行 npm run build。", status_code=503)


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(DIST), html=True), name="web")
