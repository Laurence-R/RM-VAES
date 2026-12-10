"""Provenance collectors: git state, software and hardware versions, file hashes.

Everything here only reads. Nothing imports the pipeline, so a run can be
recorded without loading TensorRT or touching the GPU beyond version queries.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
import warnings
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = (
    "torch",
    "torchvision",
    "ultralytics",
    "kornia",
    "numpy",
    "opencv-python",
    "tensorrt-cu12",
    "pyyaml",
)
"""Distributions whose versions are recorded. Missing ones are stored as ``None``."""

_HASH_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    """Hash a file in chunks.

    Args:
        path: File to hash.

    Returns:
        digest: Lowercase hex SHA-256.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo_root: Path, *args: str) -> str:
    """Run one git command in a repository.

    Args:
        repo_root: Repository directory.
        *args: Arguments after ``git``.

    Returns:
        output: Standard output without the trailing newline.

    Raises:
        RuntimeError: git is missing or the command failed.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"無法讀取 git 狀態（git {' '.join(args)}）：{exc}") from exc
    return result.stdout.rstrip("\n")


RUN_OUTPUTS = "runs/"
"""Repository folder of the run records. Untracked files under it are other runs'
outputs, not code, so they do not make a run dirty (#71)."""


def _is_run_output(path: str) -> bool:
    """Whether a ``git status --porcelain`` path is inside :data:`RUN_OUTPUTS`.

    Args:
        path: Path as porcelain prints it, relative to the repository, possibly quoted.

    Returns:
        inside: ``True`` for files under ``runs/``.
    """
    return path.strip('"').startswith(RUN_OUTPUTS)


def git_state(repo_root: Path) -> dict[str, Any]:
    """Describe the checked-out code.

    A run is only reproducible from ``commit`` when ``dirty`` is false. When it
    is true, ``git.diff`` holds the tracked changes. Untracked files are listed
    by name only, because their content is not in the diff.

    Untracked files under ``runs/`` are listed but do not count as dirty: they
    are the records of other runs not committed yet, such as the data run that
    precedes a training run. Changes to tracked files there still count.

    Args:
        repo_root: Repository directory.

    Returns:
        state: ``commit``, ``branch``, ``dirty``, and ``untracked``.

    Raises:
        RuntimeError: git is missing or ``repo_root`` is not a repository.
    """
    status = _git(repo_root, "status", "--porcelain", "--untracked-files=all")
    lines = status.splitlines()
    untracked = [line[3:] for line in lines if line.startswith("??")]
    changes = [line for line in lines if not (line.startswith("??") and _is_run_output(line[3:]))]
    return {
        "commit": _git(repo_root, "rev-parse", "HEAD"),
        "branch": _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(changes),
        "untracked": untracked,
    }


def git_diff(repo_root: Path) -> str:
    """Return staged and unstaged changes against ``HEAD``.

    Args:
        repo_root: Repository directory.

    Returns:
        diff: Unified diff, empty when the tracked files are clean.

    Raises:
        RuntimeError: git is missing or ``repo_root`` is not a repository.
    """
    return _git(repo_root, "diff", "HEAD")


def _package_versions() -> dict[str, str | None]:
    """Look up installed versions without importing the packages.

    Returns:
        versions: Distribution name to version, or ``None`` when not installed.
    """
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _driver_version() -> str | None:
    """Read the NVIDIA driver version through NVML.

    Returns:
        version: Driver version, or ``None`` when NVML is unavailable.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pynvml

            pynvml.nvmlInit()
            try:
                version = pynvml.nvmlSystemGetDriverVersion()
            finally:
                pynvml.nvmlShutdown()
    except Exception:
        # NVML fails in many ways (no driver, no library); the driver version is
        # metadata, so a missing value is stored as None instead of stopping the run.
        return None
    return version.decode() if isinstance(version, bytes) else str(version)


def _cuda_info() -> dict[str, Any]:
    """Describe the CUDA runtime and the visible GPUs.

    Returns:
        info: ``available``, ``cuda_runtime``, ``cudnn``, ``driver``, and ``devices``.
    """
    import torch

    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "name": props.name,
                    "memory_mb": props.total_memory // (1024 * 1024),
                    "capability": f"{props.major}.{props.minor}",
                }
            )
    return {
        "available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "driver": _driver_version(),
        "devices": devices,
    }


def describe_files(repo_root: Path, files: Mapping[str, Path]) -> dict[str, dict[str, Any] | None]:
    """Hash named files so a run records exactly which weights and data it used.

    Args:
        repo_root: Used to store paths relative to the repository when possible.
        files: Label to file path.

    Returns:
        described: Label to ``path``, ``sha256``, and ``size_bytes``, or ``None``
        when the file does not exist (for example no engine for a detector-only run).
    """
    described: dict[str, dict[str, Any] | None] = {}
    for label, path in files.items():
        if not path.is_file():
            described[label] = None
            continue
        resolved = path.resolve()
        try:
            shown = resolved.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            shown = str(resolved)
        described[label] = {
            "path": shown,
            "sha256": file_sha256(resolved),
            "size_bytes": resolved.stat().st_size,
        }
    return described


def environment_info(repo_root: Path, files: Mapping[str, Path]) -> dict[str, Any]:
    """Collect the software, hardware, and file versions behind one run.

    Args:
        repo_root: Repository directory.
        files: Label to file path to hash, such as weights, the TensorRT engine,
            ``uv.lock``, or a dataset manifest.

    Returns:
        info: ``python``, ``platform``, ``packages``, ``cuda``, and ``files``.
    """
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
        "cuda": _cuda_info(),
        "files": describe_files(repo_root, files),
    }
