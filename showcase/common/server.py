"""FastAPI factory shared by the LOD and ROD pages.

Each page serves the Vite build, the images next to its manifest, and a run
endpoint that calls its export. Only one run can be active per process.

API (same for both pages):

* ``GET  /api/showcase`` → page payload from ``build()``
* ``GET  /api/progress`` → ``{running, ok, done, total, message}``
* ``POST /api/run`` ``{"limit": n}`` → re-export, then the new payload
* ``GET  /media/{path}`` → file under the manifest directory

No ``from __future__ import annotations`` here: ``RunBody`` is local to
:func:`create_app`, and FastAPI must see the real class, not a string, or it
reads the request body as a query parameter.
"""

import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rmvaes.paths import REPO_ROOT
from showcase.common.progress import FAILURE_PREFIX, ProgressCallback

DIST = REPO_ROOT / "showcase" / "web" / "dist"


@dataclass(frozen=True)
class PageSpec:
    """What makes one showcase page different from the other.

    Attributes:
        title: FastAPI title.
        page: HTML entry in the Vite build, such as ``index.html``.
        default_limit: Default count for ``POST /api/run``.
        build: Returns the payload the page renders.
        run: Export callable ``(limit, on_progress) -> exit code``.
        media_root: Returns the directory ``/media`` serves from.
        busy_detail: 409 message while another run is active.
        failure_prefix: Prefix of the 500 message when the export raises.
    """

    title: str
    page: str
    default_limit: int
    build: Callable[[], dict[str, Any]]
    run: Callable[[int, ProgressCallback | None], int]
    media_root: Callable[[], Path]
    busy_detail: str
    failure_prefix: str


def create_app(spec: PageSpec) -> FastAPI:
    """Build the FastAPI app for one showcase page.

    Args:
        spec: Page-specific callables and labels.

    Returns:
        app: Ready for ``uvicorn``.
    """
    run_lock = threading.Lock()
    state_lock = threading.Lock()
    state: dict[str, Any] = {"running": False, "ok": True, "done": 0, "total": 0, "message": ""}
    app = FastAPI(title=spec.title)

    class RunBody(BaseModel):
        """How many items the next export should keep."""

        limit: int = Field(default=spec.default_limit, ge=1)

    def snapshot() -> dict[str, Any]:
        with state_lock:
            return dict(state)

    def mark_progress(done: int, total: int, message: str) -> None:
        with state_lock:
            state["done"] = done
            state["total"] = total
            state["message"] = message
            if message.startswith(FAILURE_PREFIX) or "張數必須" in message:
                state["ok"] = False

    @app.get("/api/showcase")
    def showcase() -> dict[str, Any]:
        """Return the manifest the page should paint."""
        payload = spec.build()
        progress = snapshot()
        if progress["running"] and progress["message"]:
            payload["status"] = progress["message"]
        return payload

    @app.get("/api/progress")
    def progress() -> dict[str, Any]:
        """Return the export line the start button is waiting on."""
        return snapshot()

    @app.post("/api/run")
    def run_export(body: RunBody) -> dict[str, Any]:
        """Re-export ``body.limit`` items and return the new page payload.

        ``ok`` is false when the export stopped before writing; the previous
        manifest stays on screen.
        """
        if not run_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail=spec.busy_detail)
        try:
            with state_lock:
                state.update(running=True, ok=True, done=0, total=0, message="載入模型")
            code = spec.run(body.limit, mark_progress)
            payload = spec.build()
            with state_lock:
                if code != 0:
                    state["ok"] = False
                state["running"] = False
                payload["ok"] = bool(state["ok"])
                if state["message"]:
                    payload["status"] = state["message"]
            return payload
        except HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            message = f"{spec.failure_prefix}：{exc}"
            with state_lock:
                state.update(running=False, ok=False, message=message)
            raise HTTPException(status_code=500, detail=message) from exc
        finally:
            with state_lock:
                state["running"] = False
            run_lock.release()

    @app.get("/media/{file_path:path}")
    def media(file_path: str) -> FileResponse:
        """Serve one file under the manifest directory; anything outside is 404."""
        root = spec.media_root().resolve()
        target = (root / file_path).resolve()
        if target != root and root not in target.parents:
            raise HTTPException(status_code=404, detail="找不到檔案")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="找不到檔案")
        return FileResponse(target)

    @app.get("/", response_model=None)
    def index() -> FileResponse | HTMLResponse:
        """Serve the built page, or a short note when the build is missing."""
        page = DIST / spec.page
        if page.is_file():
            return FileResponse(page)
        return HTMLResponse("前端尚未建置。請在 showcase/web 執行 npm install 與 npm run build。", status_code=503)

    if DIST.is_dir():
        app.mount("/", StaticFiles(directory=str(DIST), html=True), name="web")
    return app


def serve(app_path: str, port: int) -> None:
    """Run one page with uvicorn on localhost.

    Args:
        app_path: Import string such as ``showcase.lod.server:app``.
        port: TCP port.
    """
    import uvicorn

    print(f"http://127.0.0.1:{port}")
    uvicorn.run(app_path, host="127.0.0.1", port=port, reload=False)
