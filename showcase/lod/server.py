"""FastAPI app for the LOD comparison page (port 7860)."""

from __future__ import annotations

from showcase.common.server import PageSpec, create_app
from showcase.lod import export
from showcase.lod.present import build
from showcase.lod.settings import DEFAULT_LIMIT, active_manifest

app = create_app(
    PageSpec(
        title="LOD comparison",
        page="index.html",
        default_limit=DEFAULT_LIMIT,
        build=build,
        run=export.run,
        media_root=lambda: active_manifest()[0].parent,
        busy_detail="已有測試在跑",
        failure_prefix="測試中斷",
    )
)
