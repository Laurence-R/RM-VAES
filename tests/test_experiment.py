"""Run records: folder layout, provenance, metrics, failure handling, MLflow mirror."""

import hashlib
import json
import logging
import os
import re
import subprocess
from pathlib import Path

import pytest

from rmvaes.experiment import start_run
from rmvaes.experiment.environment import describe_files, file_sha256, git_diff, git_state
from rmvaes.experiment.run import flatten
from rmvaes.paths import REPO_ROOT


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "test")
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def runs_dir(tmp_path):
    return tmp_path / "runs"


def _start(repo, runs_dir, name="a", config=None, **kwargs):
    kwargs.setdefault("use_mlflow", False)
    return start_run(
        name=name, experiment="exp", config={"x": {"y": 1}} if config is None else config,
        runs_dir=runs_dir, repo_root=repo, **kwargs,
    )


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_folder_layout(repo, runs_dir):
    with _start(repo, runs_dir) as run:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}-a", run.name)
        assert _read(run.path / "run.json")["status"] == "running"
    for name in ("run.json", "config.json", "git.json", "git.diff", "environment.json", "run.log"):
        assert (run.path / name).is_file(), name
    assert _read(run.path / "config.json") == {"x": {"y": 1}}
    info = _read(run.path / "run.json")
    assert info["status"] == "finished"
    assert info["experiment"] == "exp"
    assert info["duration_s"] >= 0
    assert _read(run.path / "git.json")["commit"] == _git(repo, "rev-parse", "HEAD")
    environment = _read(run.path / "environment.json")
    assert {"python", "platform", "packages", "cuda", "files"} <= set(environment)
    assert {"segmenter_pt", "segmenter_engine", "uv_lock"} <= set(environment["files"])
    assert "torch" in environment["packages"]


def test_clean_tree_is_not_dirty(repo):
    state = git_state(repo)
    assert state["dirty"] is False
    assert state["untracked"] == []
    assert git_diff(repo) == ""


def test_dirty_tree_is_recorded(repo, runs_dir):
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    (repo / "new.py").write_text("print(1)\n", encoding="utf-8")
    with _start(repo, runs_dir) as run:
        pass
    state = _read(run.path / "git.json")
    assert state["dirty"] is True
    assert state["untracked"] == ["new.py"]
    diff = (run.path / "git.diff").read_text(encoding="utf-8")
    assert "-one" in diff and "+two" in diff


def test_existing_run_is_not_overwritten(repo, runs_dir):
    with _start(repo, runs_dir) as first:
        pass
    before = (first.path / "run.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError), _start(repo, runs_dir):
        pass
    assert (first.path / "run.json").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("name", ["", "../x", "a b", "a/b", "-a", ".hidden"])
def test_invalid_name_creates_nothing(repo, runs_dir, name):
    with pytest.raises(ValueError), _start(repo, runs_dir, name=name):
        pass
    assert not runs_dir.exists() or list(runs_dir.iterdir()) == []


def test_config_must_be_json_serializable(repo, runs_dir):
    with pytest.raises(TypeError), _start(repo, runs_dir, config={"p": Path(".")}):
        pass
    assert not runs_dir.exists() or list(runs_dir.iterdir()) == []


def test_metrics_written_once_per_split(repo, runs_dir):
    with _start(repo, runs_dir) as run:
        run.log_metrics("test", {"map50": 0.63, "f1": None}, {"car": {"map50": 0.8}})
        with pytest.raises(ValueError):
            run.log_metrics("test", {"map50": 0.1})
        with pytest.raises(TypeError):
            run.log_metrics("val", {"map50": "0.5"})
        run.log_metrics("val", {"map50": 0.6})
    metrics = _read(run.path / "metrics.json")
    assert metrics["test"]["overall"] == {"map50": 0.63, "f1": None}
    assert metrics["test"]["per_class"] == {"car": {"map50": 0.8}}
    assert set(metrics) == {"test", "val"}


def test_failure_is_recorded_and_reraised(repo, runs_dir):
    with pytest.raises(RuntimeError, match="boom"), _start(repo, runs_dir) as run:
        raise RuntimeError("boom")
    info = _read(run.path / "run.json")
    assert info["status"] == "failed"
    assert info["error"] == "RuntimeError: boom"
    assert "boom" in (run.path / "run.log").read_text(encoding="utf-8")


def test_logging_goes_to_run_log_and_root_level_is_restored(repo, runs_dir):
    root = logging.getLogger()
    before = (root.level, len(root.handlers))
    with _start(repo, runs_dir) as run:
        logging.getLogger("some.library").info("hello from a library")
    assert "hello from a library" in (run.path / "run.log").read_text(encoding="utf-8")
    assert (root.level, len(root.handlers)) == before


def test_file_cannot_leave_run_folder(repo, runs_dir):
    with _start(repo, runs_dir) as run:
        assert run.file("best.pt").parent == run.path.resolve()
        with pytest.raises(ValueError):
            run.file("../escape.txt")


def test_flatten():
    assert flatten({"a": {"b": 1, "c": [1, 2]}, "d": 2}) == {"a.b": 1, "a.c": [1, 2], "d": 2}


def test_file_hash_and_description(tmp_path):
    target = tmp_path / "w.bin"
    target.write_bytes(b"abc")
    assert file_sha256(target) == hashlib.sha256(b"abc").hexdigest()
    described = describe_files(tmp_path, {"w": target, "missing": tmp_path / "none"})
    assert described["w"] == {"path": "w.bin", "sha256": hashlib.sha256(b"abc").hexdigest(), "size_bytes": 3}
    assert described["missing"] is None


def test_extra_files_are_hashed(repo, runs_dir, tmp_path):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("data\n", encoding="utf-8")
    with _start(repo, runs_dir, files={"dataset_manifest": manifest}) as run:
        pass
    recorded = _read(run.path / "environment.json")["files"]["dataset_manifest"]
    assert recorded["sha256"] == file_sha256(manifest)


def test_mlflow_mirror(repo, runs_dir, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_KEEP_RUN_ACTIVE", raising=False)
    uri_before = mlflow.get_tracking_uri()

    with _start(repo, runs_dir, use_mlflow=True, tags={"method": "lr"}) as ok:
        assert os.environ["MLFLOW_TRACKING_URI"].endswith("/runs/mlflow.db")
        assert os.environ["MLFLOW_KEEP_RUN_ACTIVE"] == "1"
        # A training callback can only join this run if it is open here.
        assert mlflow.active_run() is not None
        ok.log_metrics("test", {"map50": 0.5}, {"car": {"map50": 0.7}})
    with pytest.raises(RuntimeError), _start(repo, runs_dir, name="b", use_mlflow=True):
        raise RuntimeError("boom")

    assert "MLFLOW_TRACKING_URI" not in os.environ
    assert "MLFLOW_KEEP_RUN_ACTIVE" not in os.environ
    assert mlflow.get_tracking_uri() == uri_before
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{(runs_dir / 'mlflow.db').resolve().as_posix()}")
    experiment = client.get_experiment_by_name("exp")
    runs = {r.info.run_name: r for r in client.search_runs([experiment.experiment_id])}
    good = runs[ok.name]
    assert good.info.status == "FINISHED"
    assert good.data.params["x.y"] == "1"
    assert good.data.metrics["test/overall/map50"] == 0.5
    assert good.data.metrics["test/class/car/map50"] == 0.7
    assert good.data.tags["method"] == "lr"
    assert good.data.tags["git.commit"] == _git(repo, "rev-parse", "HEAD")
    assert good.data.tags["git.dirty"] == "False"
    assert runs[next(n for n in runs if n.endswith("-b"))].info.status == "FAILED"


def _ignored_by_repo(relative: str) -> bool:
    """Ask the real repository's .gitignore whether a path would be left out of commits."""
    result = subprocess.run(["git", "-C", str(REPO_ROOT), "check-ignore", "-q", relative], capture_output=True)
    return result.returncode == 0


def test_gitignore_tracks_only_the_small_record_files(repo, runs_dir):
    with _start(repo, runs_dir) as run:
        run.log_metrics("test", {"map50": 0.5})
    written = {f.name for f in run.path.iterdir()}
    assert written >= {"run.json", "config.json", "metrics.json", "git.json", "environment.json", "git.diff", "run.log"}
    tracked = {name for name in written if not _ignored_by_repo(f"runs/{run.name}/{name}")}
    assert tracked == {"run.json", "config.json", "metrics.json", "git.json", "environment.json"}
    # Anything a training or evaluation script adds next to the record stays local.
    assert _ignored_by_repo(f"runs/{run.name}/best.pt")
    assert _ignored_by_repo(f"runs/{run.name}/predictions/a.txt")
    assert _ignored_by_repo("runs/mlflow.db")
