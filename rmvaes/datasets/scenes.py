"""Tell which frames show the same scene, using small grayscale thumbnails.

Neither ROD nor LOD ships timestamps or sequence ids, so scene groups have to
come from the images themselves. These are pure functions over arrays.
"""

from __future__ import annotations

import numpy as np

THUMBNAIL_SHAPE = (58, 90)
"""``(rows, cols)`` of a thumbnail: a ROD frame (1856 x 2880) divided by 32."""


def block_mean(image: np.ndarray, shape: tuple[int, int] = THUMBNAIL_SHAPE) -> np.ndarray:
    """Shrink a single-channel image by averaging equal blocks.

    Rows and columns left over after the last full block are dropped.

    Args:
        image: 2-D array.
        shape: Output ``(rows, cols)``.

    Returns:
        thumbnail: Float32 array of ``shape``.

    Raises:
        ValueError: ``image`` is not 2-D or is smaller than ``shape``.
    """
    rows, cols = shape
    if image.ndim != 2 or image.shape[0] < rows or image.shape[1] < cols:
        raise ValueError(f"需要至少 {shape} 的單通道影像，收到 {image.shape}")
    block_h, block_w = image.shape[0] // rows, image.shape[1] // cols
    cropped = image[: rows * block_h, : cols * block_w].astype(np.float32)
    return cropped.reshape(rows, block_h, cols, block_w).mean(axis=(1, 3))


def normalize_thumbnails(thumbnails: np.ndarray) -> np.ndarray:
    """Make thumbnails comparable across exposures.

    A log compresses the dynamic range, then each thumbnail is shifted to zero
    mean and scaled to unit length, so a dot product is the correlation.

    Args:
        thumbnails: Array of shape ``(N, rows, cols)`` with non-negative values.

    Returns:
        vectors: Float32 array of shape ``(N, rows * cols)``. A constant
        thumbnail becomes all zeros.
    """
    flat = np.log1p(np.asarray(thumbnails, dtype=np.float32)).reshape(len(thumbnails), -1)
    flat -= flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.where(norms > 0, norms, 1.0)


def adjacent_similarity(vectors: np.ndarray) -> np.ndarray:
    """Correlation between each frame and the next one in the given order.

    Args:
        vectors: Output of :func:`normalize_thumbnails`.

    Returns:
        similarity: Array of length ``N - 1`` with values in ``[-1, 1]``.
    """
    return np.sum(vectors[:-1] * vectors[1:], axis=1)
