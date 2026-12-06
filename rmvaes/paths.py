"""Repository locations shared by the pipeline and the scripts."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO_ROOT / "weights"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
"""Committed dataset lists (file names and SHA-256). The images are not in the repository."""
RUNS_DIR = REPO_ROOT / "runs"
"""Experiment run folders. Only each run's small record files are committed."""
SEGMENTER_WEIGHTS = WEIGHTS_DIR / "yolo26n-sem-dark-hbd.pt"
"""High-bit-depth dark-region segmenter of the pipeline (#42): trained with ultralytics-hbd on
denoised, BT.709-encoded 16-bit SBU-LOD. Its FP16 engine sits beside it as ``.engine``."""
LEGACY_SEGMENTER_WEIGHTS = WEIGHTS_DIR / "yolo26n-sem-dark.pt"
"""IMP2026's segmenter (8-bit, green-shifted SBU), used only by the ``l-r`` baseline."""
PROTECTOR_WEIGHTS = WEIGHTS_DIR / "yolo26n-seg.pt"
"""COCO-pretrained YOLO26n-seg, the optional object protector (#57). Ultralytics downloads it
by name; its end-to-end FP16 engine (``scripts/export_engine.py --protector``) sits beside it."""


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a config path against the repository root.

    Args:
        value: Absolute path, or path relative to the repository root.

    Returns:
        path: Absolute path.
    """
    path = Path(value)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()
