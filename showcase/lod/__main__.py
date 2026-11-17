"""Serve the LOD comparison page: ``uv run python -m showcase.lod``."""

from showcase.common.server import serve
from showcase.lod.settings import SERVER_PORT

if __name__ == "__main__":
    serve("showcase.lod.server:app", SERVER_PORT)
