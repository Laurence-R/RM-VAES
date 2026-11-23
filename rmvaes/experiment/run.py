"""One experiment run: a folder of records, mirrored into MLflow.

The run folder is the source of truth. MLflow is a view for comparing runs and
can be rebuilt from the folders, so every file is written before anything is
sent to MLflow. See ``docs/ARCHITECTURE.md`` for the folder layout.
"""

from __future__ import annotations

import json
import logging
import numbers
import os
import re
import sys
import traceback
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

from rmvaes.experiment.environment import environment_info, git_diff, git_state
from rmvaes.paths import REPO_ROOT, RUNS_DIR, SEGMENTER_WEIGHTS

RUN_FILE = "run.json"
CONFIG_FILE = "config.json"
GIT_FILE = "git.json"
DIFF_FILE = "git.diff"
ENVIRONMENT_FILE = "environment.json"
METRICS_FILE = "metrics.json"
LOG_FILE = "run.log"

STATUS_RUNNING = "running"
STATUS_FINISHED = "finished"
STATUS_FAILED = "failed"

_ENV_URI = "MLFLOW_TRACKING_URI"
_ENV_KEEP = "MLFLOW_KEEP_RUN_ACTIVE"

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._=-]*$")
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def _write_json(path: Path, document: Any) -> None:
    """Write JSON atomically so an interrupted run never leaves a half-written file.

    Args:
        path: Destination file.
        document: JSON-serializable value. Anything else raises ``TypeError``.
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def flatten(document: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings into dotted keys.

    Args:
        document: Nested configuration.
        prefix: Key prefix for the recursion.

    Returns:
        flat: ``{"a.b": value}``. Lists and other values are kept as they are.
    """
    flat: dict[str, Any] = {}
    for key, value in document.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def _check_scores(scores: Mapping[str, Any], where: str) -> dict[str, float | None]:
    """Require plain numbers so a metrics file never holds a string that looks like a result.

    Args:
        scores: Metric name to value.
        where: Description used in the error message.

    Returns:
        checked: Metric name to ``float`` or ``None`` (for example no ground truth).

    Raises:
        TypeError: A value is neither a number nor ``None``.
    """
    checked: dict[str, float | None] = {}
    for key, value in scores.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, numbers.Real)):
            raise TypeError(f"{where} 的指標 {key!r} 必須是數字或 None，收到 {type(value).__name__}")
        checked[key] = None if value is None else float(value)
    return checked


class Run:
    """Handle of an open run. Create it with :func:`start_run`.

    Attributes:
        path: The run folder.
        name: Folder name, ``<YYYY-MM-DD>-<name>``.
    """

    def __init__(self, path: Path, mlflow_module: Any | None) -> None:
        """Bind the handle to an existing run folder.

        Args:
            path: Run folder created by :func:`start_run`.
            mlflow_module: Imported ``mlflow`` with an active run, or ``None``.
        """
        self.path = path
        self.name = path.name
        self._mlflow = mlflow_module
        self._metrics: dict[str, Any] = {}

    def file(self, filename: str) -> Path:
        """Return a path inside the run folder for outputs such as weights or plots.

        Args:
            filename: Relative file name.

        Returns:
            path: Absolute path under the run folder.

        Raises:
            ValueError: ``filename`` would leave the run folder.
        """
        target = (self.path / filename).resolve()
        if self.path.resolve() not in target.parents:
            raise ValueError(f"檔名不能跳出 run 資料夾：{filename}")
        return target

    def log_metrics(
        self,
        split: str,
        overall: Mapping[str, Any],
        per_class: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Record the scores of one data split.

        A split can be written once. Scores are results, so a second write
        raises instead of replacing the first.

        Args:
            split: ``train``, ``val``, ``test``, or another label.
            overall: Metric name to value for the whole split.
            per_class: Class name to metric name to value.

        Raises:
            ValueError: ``split`` was already recorded.
            TypeError: A value is neither a number nor ``None``.
        """
        if split in self._metrics:
            raise ValueError(f"split {split!r} 的指標已經記錄過，不能覆蓋")
        record = {
            "overall": _check_scores(overall, split),
            "per_class": {name: _check_scores(scores, f"{split}/{name}") for name, scores in (per_class or {}).items()},
        }
        self._metrics[split] = record
        _write_json(self.path / METRICS_FILE, self._metrics)
        if self._mlflow is not None:
            self._mirror_metrics(split, record)

    def _mirror_metrics(self, split: str, record: Mapping[str, Any]) -> None:
        """Send one split to MLflow. ``None`` values are skipped there.

        Args:
            split: Split label.
            record: Checked ``overall`` and ``per_class`` scores.
        """
        assert self._mlflow is not None
        for key, value in record["overall"].items():
            if value is not None:
                self._mlflow.log_metric(f"{split}/overall/{key}", value)
        for class_name, scores in record["per_class"].items():
            for key, value in scores.items():
                if value is not None:
                    self._mlflow.log_metric(f"{split}/class/{class_name}/{key}", value)


def _attach_log(path: Path) -> tuple[logging.Handler, int]:
    """Send Python logging, including ultralytics', to ``run.log``.

    Args:
        path: Run folder.

    Returns:
        handler: The attached file handler.
        previous_level: Root logger level to restore.
    """
    handler = logging.FileHandler(path / LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.setLevel(logging.INFO)
    root = logging.getLogger()
    previous = root.level
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    root.addHandler(handler)
    return handler, previous


def _detach_log(handler: logging.Handler, previous_level: int) -> None:
    """Undo :func:`_attach_log` and release the file.

    Args:
        handler: Handler returned by :func:`_attach_log`.
        previous_level: Root logger level to restore.
    """
    root = logging.getLogger()
    root.removeHandler(handler)
    handler.close()
    root.setLevel(previous_level)


def _start_mlflow(
    runs_dir: Path,
    experiment: str,
    run_name: str,
    params: Mapping[str, Any],
    tags: Mapping[str, str],
) -> tuple[Any, dict[str, str | None]]:
    """Open an MLflow run on the local SQLite database.

    The tracking URI is always set explicitly, never left to MLflow's default,
    which changes between versions. The environment variable is set as well so
    the ultralytics MLflow callback logs into the same database and joins this
    run. That callback calls ``mlflow.end_run()`` when training ends unless
    ``MLFLOW_KEEP_RUN_ACTIVE`` is set; without it, metrics logged after training
    would silently open a second run.

    Args:
        runs_dir: Folder holding ``mlflow.db``.
        experiment: MLflow experiment name.
        run_name: Run folder name.
        params: Flattened configuration.
        tags: Tags to attach.

    Returns:
        mlflow: The imported module, with the run active.
        previous: Tracking URI and environment values to restore on exit.
    """
    import mlflow

    uri = f"sqlite:///{(runs_dir / 'mlflow.db').resolve().as_posix()}"
    previous = {
        "uri": mlflow.get_tracking_uri(),
        _ENV_URI: os.environ.get(_ENV_URI),
        _ENV_KEEP: os.environ.get(_ENV_KEEP),
    }
    os.environ[_ENV_URI] = uri
    os.environ[_ENV_KEEP] = "1"
    mlflow.set_tracking_uri(uri)
    try:
        mlflow.set_experiment(experiment)
        mlflow.start_run(run_name=run_name)
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.set_tags(dict(tags))
    except BaseException:
        _stop_mlflow(mlflow, previous, failed=True)
        raise
    return mlflow, previous


def _stop_mlflow(mlflow: Any, previous: Mapping[str, str | None], failed: bool) -> None:
    """Close the MLflow run and restore the process-wide settings.

    Args:
        mlflow: Imported module.
        previous: Values returned by :func:`_start_mlflow`.
        failed: Whether the run raised.
    """
    if mlflow.active_run() is not None:
        mlflow.end_run("FAILED" if failed else "FINISHED")
    mlflow.set_tracking_uri(previous["uri"])
    for name in (_ENV_URI, _ENV_KEEP):
        if previous[name] is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous[name]


@contextmanager
def start_run(
    name: str,
    experiment: str,
    config: Mapping[str, Any],
    *,
    tags: Mapping[str, str] | None = None,
    files: Mapping[str, Path] | None = None,
    runs_dir: Path = RUNS_DIR,
    repo_root: Path = REPO_ROOT,
    use_mlflow: bool = True,
) -> Iterator[Run]:
    """Create ``runs/<YYYY-MM-DD>-<name>/`` and record everything needed to repeat the run.

    Written at the start: ``run.json`` (status ``running``), ``config.json``,
    ``git.json``, ``git.diff``, ``environment.json``. Written during the run:
    ``metrics.json`` and ``run.log``. On exit ``run.json`` gets the final status,
    and an exception is logged and re-raised.

    ``name`` and ``experiment`` have no defaults on purpose: a run that cannot
    be told apart from another is not a record.

    Args:
        name: Short run name, for example ``lr-seed0``. Letters, digits, ``.``, ``_``,
            ``=`` and ``-`` only.
        experiment: Group in MLflow, for example ``main-table`` or ``ablation-mask``.
        config: Resolved, JSON-serializable configuration. With Hydra pass
            ``OmegaConf.to_container(cfg, resolve=True)``.
        tags: Extra labels, stored in ``run.json`` and as MLflow tags.
        files: Label to path of files whose SHA-256 is recorded, such as detector
            weights or a dataset manifest. The segmenter weights, the TensorRT
            engine, and ``uv.lock`` are always recorded.
        runs_dir: Parent folder of run folders and ``mlflow.db``.
        repo_root: Repository whose commit and diff are recorded.
        use_mlflow: Mirror params and metrics into MLflow. Turn off in tests.

    Yields:
        run: Handle for logging metrics and resolving output paths.

    Raises:
        ValueError: ``name`` has unsupported characters.
        FileExistsError: The run folder already exists. Results are never overwritten.
        TypeError: ``config`` is not JSON-serializable.
        RuntimeError: git is unavailable.
    """
    if not _NAME.match(name):
        raise ValueError(f"run 名稱只能用英數字與 . _ = -，且要以英數字開頭：{name!r}")
    path = runs_dir / f"{date.today().isoformat()}-{name}"
    if path.exists():
        raise FileExistsError(f"run 資料夾已存在，不會覆蓋：{path}")
    json.dumps(dict(config))  # raises TypeError before anything is created

    started = datetime.now().astimezone()
    tag_map = dict(tags or {})
    record_files = {
        "segmenter_pt": SEGMENTER_WEIGHTS,
        "segmenter_engine": SEGMENTER_WEIGHTS.with_suffix(".engine"),
        "uv_lock": repo_root / "uv.lock",
        **(files or {}),
    }
    git = git_state(repo_root)
    diff = git_diff(repo_root)
    environment = environment_info(repo_root, record_files)
    run_info: dict[str, Any] = {
        "name": path.name,
        "experiment": experiment,
        "status": STATUS_RUNNING,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": None,
        "duration_s": None,
        "argv": sys.argv,
        "tags": tag_map,
        "error": None,
    }

    runs_dir.mkdir(parents=True, exist_ok=True)
    path.mkdir()  # raises FileExistsError if another process took the name meanwhile
    _write_json(path / CONFIG_FILE, dict(config))
    _write_json(path / GIT_FILE, git)
    (path / DIFF_FILE).write_text(diff, encoding="utf-8")
    _write_json(path / ENVIRONMENT_FILE, environment)
    _write_json(path / RUN_FILE, run_info)

    handler, previous_level = _attach_log(path)
    logger = logging.getLogger("rmvaes.experiment")
    mlflow_module: Any | None = None
    previous: Mapping[str, str | None] = {}
    failed = False
    try:
        logger.info(
            "run 開始：%s（commit %s%s）", path.name, git["commit"][:10], "，有未提交的修改" if git["dirty"] else ""
        )
        if use_mlflow:
            mlflow_tags = {**tag_map, "git.commit": git["commit"], "git.dirty": str(git["dirty"]), "run_dir": path.name}
            mlflow_module, previous = _start_mlflow(runs_dir, experiment, path.name, flatten(config), mlflow_tags)
        yield Run(path, mlflow_module)
    except BaseException as exc:
        failed = True
        run_info["error"] = f"{type(exc).__name__}: {exc}"
        logger.error("run 失敗：\n%s", traceback.format_exc())
        raise
    finally:
        finished = datetime.now().astimezone()
        run_info.update(
            status=STATUS_FAILED if failed else STATUS_FINISHED,
            finished_at=finished.isoformat(timespec="seconds"),
            duration_s=round((finished - started).total_seconds(), 1),
        )
        if not failed:
            logger.info("run 完成，耗時 %.1f 秒", run_info["duration_s"])
        _write_json(path / RUN_FILE, run_info)
        _detach_log(handler, previous_level)
        if mlflow_module is not None:
            _stop_mlflow(mlflow_module, previous, failed)
