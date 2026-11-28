"""Read every ROD and LOD image once: SHA-256 plus a small thumbnail.

The cache feeds scene grouping and the dataset lists. It is safe to stop and
run again; finished files are skipped. ROD is about 320 GB, so expect roughly
half an hour or more on a hard disk.

    uv run python scripts/index_datasets.py --data-root E:/datasets
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from rmvaes.datasets.layout import IMAGE_SETS
from rmvaes.datasets.rod import RAW_BYTES, RAW_HEIGHT, RAW_WIDTH
from rmvaes.datasets.scenes import block_mean
from rmvaes.paths import REPO_ROOT

CACHE_DIR = REPO_ROOT / ".cache" / "dataset-index"
SAVE_EVERY = 500


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="建立資料集索引：每個檔案的 SHA-256 與縮圖")
    parser.add_argument("--data-root", required=True, help="含 ROD/ 與 LOD/ 的資料夾")
    parser.add_argument("--sets", nargs="*", default=list(IMAGE_SETS), choices=list(IMAGE_SETS))
    return parser.parse_args()


def natural_key(path: Path) -> list:
    """Sort ``2.JPG`` before ``10.JPG``.

    Args:
        path: File path.

    Returns:
        key: Text and number chunks of the file name.
    """
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def thumbnail_of(data: bytes, kind: str) -> np.ndarray:
    """Decode one file and shrink it.

    Args:
        data: File content.
        kind: ``rod-raw`` or ``image``.

    Returns:
        thumbnail: Float32 grayscale thumbnail.

    Raises:
        ValueError: The file cannot be decoded or has the wrong size.
    """
    if kind == "rod-raw":
        if len(data) != RAW_BYTES:
            raise ValueError(f"ROD RAW 大小不符：{len(data)} bytes")
        raw = np.frombuffer(data, dtype=np.uint8)
        mosaic = raw[0::3].astype(np.uint32) | (raw[1::3].astype(np.uint32) << 8) | (raw[2::3].astype(np.uint32) << 16)
        return block_mean(mosaic.reshape(RAW_HEIGHT, RAW_WIDTH))
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("無法解碼影像")
    return block_mean(image)


def save_cache(path: Path, entries: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write the cache through a temporary file so an interrupt cannot corrupt it.

    Args:
        path: Destination ``.npz``.
        entries: File name to ``(sha256, thumbnail)``.
    """
    names = sorted(entries, key=lambda name: natural_key(Path(name)))
    buffer = io.BytesIO()
    np.savez(
        buffer,
        names=np.array(names),
        sha256=np.array([entries[name][0] for name in names]),
        thumbnails=np.stack([entries[name][1] for name in names]),
    )
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(buffer.getvalue())
    temporary.replace(path)


def index_set(set_name: str, folder: Path, kind: str) -> None:
    """Index one folder of images.

    Args:
        set_name: Cache name.
        folder: Image folder.
        kind: Decoder passed to :func:`thumbnail_of`.

    Raises:
        FileNotFoundError: The folder is missing or empty.
    """
    files = sorted((p for p in folder.glob("*") if p.is_file()), key=natural_key) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(f"找不到影像：{folder}")
    cache = CACHE_DIR / f"{set_name}.npz"
    entries: dict[str, tuple[str, np.ndarray]] = {}
    if cache.is_file():
        stored = np.load(cache)
        entries = {str(n): (str(h), t) for n, h, t in zip(stored["names"], stored["sha256"], stored["thumbnails"])}
    todo = [p for p in files if p.name not in entries]
    print(f"[{set_name}] 共 {len(files)} 張，待處理 {len(todo)}", flush=True)
    started = time.time()
    # One reader thread keeps the disk reading sequentially while this thread hashes.
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = None
        for index, path in enumerate(todo):
            current = pending if pending is not None else reader.submit(path.read_bytes)
            pending = reader.submit(todo[index + 1].read_bytes) if index + 1 < len(todo) else None
            data = current.result()
            entries[path.name] = (hashlib.sha256(data).hexdigest(), thumbnail_of(data, kind))
            if (index + 1) % SAVE_EVERY == 0:
                save_cache(cache, entries)
                rate = (index + 1) / (time.time() - started)
                print(f"[{set_name}] {index + 1}/{len(todo)}（{rate:.1f} 張/秒）", flush=True)
    if todo:
        save_cache(cache, entries)
    print(f"[{set_name}] 完成", flush=True)


def main() -> None:
    """Index the requested image sets."""
    args = parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)
    for name in args.sets:
        relative, kind = IMAGE_SETS[name]
        index_set(name, root / relative, kind)


if __name__ == "__main__":
    main()
