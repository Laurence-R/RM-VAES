"""FastAPI app for the ROD night-RAW page (port 7861)."""

from __future__ import annotations

from showcase.common.server import PageSpec, create_app
from showcase.rod import export
from showcase.rod.present import build
from showcase.rod.settings import DEFAULT_LIMIT, OUTPUT_DIR

app = create_app(
    PageSpec(
        title="ROD application",
        page="rod.html",
        default_limit=DEFAULT_LIMIT,
        build=build,
        run=export.run,
        media_root=lambda: OUTPUT_DIR,
        busy_detail="已有處理在跑",
        failure_prefix="處理中斷",
    )
)
