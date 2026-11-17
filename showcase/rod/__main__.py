"""Serve the ROD night-RAW page: ``uv run python -m showcase.rod``."""

from showcase.common.server import serve
from showcase.rod.settings import SERVER_PORT

if __name__ == "__main__":
    serve("showcase.rod.server:app", SERVER_PORT)
