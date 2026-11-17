"""The shared FastAPI factory, exercised with a fake page (no GPU, no data)."""

import pytest
from fastapi.testclient import TestClient

from showcase.common.server import PageSpec, create_app


@pytest.fixture
def client(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"jpeg")
    calls = []

    def run(limit, on_progress):
        calls.append(limit)
        on_progress(1, 1, "完成")
        return 0

    spec = PageSpec(
        title="test",
        page="missing.html",
        default_limit=2,
        build=lambda: {"ok": True, "status": "idle", "cases": []},
        run=run,
        media_root=lambda: tmp_path,
        busy_detail="busy",
        failure_prefix="fail",
    )
    test_client = TestClient(create_app(spec))
    test_client.calls = calls
    return test_client


def test_showcase_and_progress(client):
    assert client.get("/api/showcase").json()["status"] == "idle"
    assert client.get("/api/progress").json()["running"] is False


def test_run_uses_default_limit_and_reports_status(client):
    body = client.post("/api/run", json={}).json()
    assert client.calls == [2]
    assert body["ok"] is True
    assert body["status"] == "完成"
    assert client.post("/api/run", json={"limit": 0}).status_code == 422


def test_media_serves_files_and_blocks_traversal(client):
    assert client.get("/media/images/a.jpg").content == b"jpeg"
    assert client.get("/media/images/missing.jpg").status_code == 404
    assert client.get("/media/..%2F..%2Fpyproject.toml").status_code == 404
