"""Build fixed evaluation, tuning, and training lists from frame ids.

Both datasets number frames in capture order, and neighbouring numbers often
show the same place. Frames are therefore never split one by one: they move in
blocks of consecutive ids, and frames next to a protected split are left out
(the "guard"). Similarity scores are not used to find scene boundaries; they
miss continuous scenes when large objects move.

These are pure functions. The same inputs and seed give the same lists.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


def within_guard(frame_id: int, protected: np.ndarray, guard: int) -> bool:
    """Check whether a frame is close to any protected frame.

    Args:
        frame_id: Candidate id.
        protected: Sorted array of protected ids.
        guard: Largest id distance that still counts as close.

    Returns:
        close: True when some protected id is within ``guard``.
    """
    if protected.size == 0:
        return False
    index = int(np.searchsorted(protected, frame_id))
    neighbours = protected[max(index - 1, 0) : index + 1]
    return bool(np.min(np.abs(neighbours - frame_id)) <= guard)


def pick_tuning_blocks(eligible: Sequence[int], blocks: int, length: int, seed: int) -> list[list[int]]:
    """Pick short runs of consecutive frames spread over the whole id range.

    The eligible ids are cut into ``blocks`` equal strata and one run of
    ``length`` consecutive numbers is drawn inside each, so the tuning frames
    come from many places instead of one stretch of road.

    Args:
        eligible: Ids that may be used, in any order.
        blocks: Number of runs.
        length: Frames per run.
        seed: Random seed.

    Returns:
        runs: ``blocks`` lists of ``length`` consecutive ids.

    Raises:
        ValueError: A stratum has no run of ``length`` consecutive ids.
    """
    ordered = np.array(sorted(eligible), dtype=np.int64)
    rng = np.random.default_rng(seed)
    runs: list[list[int]] = []
    for number, stratum in enumerate(np.array_split(ordered, blocks)):
        starts = [i for i in range(len(stratum) - length + 1) if stratum[i + length - 1] - stratum[i] == length - 1]
        if not starts:
            raise ValueError(f"第 {number} 層沒有連續 {length} 張的區段")
        start = int(rng.choice(starts))
        runs.append([int(v) for v in stratum[start : start + length]])
    return runs


def group_by_offset(ids: Iterable[int], size: int) -> dict[int, int]:
    """Number consecutive-id groups, counted from the smallest id.

    Used as the resampling unit for block bootstrap.

    Args:
        ids: Frame ids of one condition.
        size: Id span of one group.

    Returns:
        groups: Frame id to group number.
    """
    values = [int(v) for v in ids]
    first = min(values)
    return {v: (v - first) // size for v in values}


def chunk(ids: Sequence[int], size: int) -> list[list[int]]:
    """Cut sorted ids into blocks of ``size`` frames. The last one may be shorter.

    Args:
        ids: Frame ids.
        size: Frames per block.

    Returns:
        blocks: Lists of ids in order.
    """
    ordered = sorted(int(v) for v in ids)
    return [ordered[i : i + size] for i in range(0, len(ordered), size)]


def _class_deviation(
    assignment: Sequence[str],
    block_counts: np.ndarray,
    ratios: Mapping[str, float],
) -> float:
    """Largest relative error of any class share in any split.

    Args:
        assignment: Split name of every block.
        block_counts: Boxes per ``(block, class)``.
        ratios: Target share of each split.

    Returns:
        deviation: ``max |share - target| / target``.
    """
    totals = block_counts.sum(axis=0)
    worst = 0.0
    names = np.array(assignment)
    for split, target in ratios.items():
        share = block_counts[names == split].sum(axis=0) / totals
        worst = max(worst, float(np.max(np.abs(share - target)) / target))
    return worst


def _guarded_deviation(
    frame_split: np.ndarray,
    frame_counts: np.ndarray,
    split_count: int,
    protected: int,
    guard: int,
) -> float:
    """Worst class deviation of the final lists, after the guard frames are removed.

    Args:
        frame_split: Split index of every frame, in sorted id order.
        frame_counts: Boxes per ``(frame, class)``, same order.
        split_count: Number of splits.
        protected: Index of the split whose neighbours are removed.
        guard: Number of positions on each side.

    Returns:
        deviation: ``max |class share / frame share - 1|`` over splits and classes.
    """
    inside = frame_split == protected
    near = np.convolve(inside, np.ones(2 * guard + 1), mode="same") > 0
    keep = ~(near & ~inside)
    onehot = (frame_split[None, :] == np.arange(split_count)[:, None]) & keep[None, :]
    boxes = onehot.astype(np.float64) @ frame_counts
    frames = onehot.sum(axis=1).astype(np.float64)
    share = boxes / boxes.sum(axis=0)
    return float(np.max(np.abs(share / (frames / frames.sum())[:, None] - 1)))


def assign_blocks(
    blocks: Sequence[Sequence[int]],
    labels: Mapping[int, Sequence[str]],
    ratios: Mapping[str, float],
    seed: int,
    trials: int = 20000,
    guard: int = 0,
    protected: str = "test",
) -> tuple[list[str], float]:
    """Assign whole blocks to splits, keeping every class close to the target ratios.

    Draws ``trials`` random assignments with the requested number of blocks per
    split and keeps the one whose worst class is closest to its target. Only
    ground-truth labels are used, never any detector output.

    With ``guard`` set, each candidate is scored on the lists that remain after
    :func:`guard_frames` removes the neighbours of ``protected``, so the final
    lists are balanced rather than the lists before the guard.

    Args:
        blocks: Output of :func:`chunk`.
        labels: Frame id to the class name of each of its boxes.
        ratios: Split name to share. Must sum to 1. The first split listed takes
            the blocks left over after rounding.
        seed: Random seed.
        trials: Number of random assignments to try.
        guard: Positions on each side of ``protected`` that are removed. ``0``
            scores the lists before any guard.
        protected: Split whose neighbours the guard removes.

    Returns:
        assignment: Split name of every block.
        deviation: Worst relative class error of the chosen assignment. Without
        a guard it is ``max |share - target| / target``; with a guard it is
        ``max |class share / frame share - 1|`` of the final lists.

    Raises:
        ValueError: ``ratios`` does not sum to 1, or ``protected`` is not a split.
    """
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"比例加總必須是 1：{dict(ratios)}")
    if guard and protected not in ratios:
        raise ValueError(f"找不到要保護的 split：{protected}")
    classes = sorted({name for names in labels.values() for name in names})
    column = {name: i for i, name in enumerate(classes)}
    counts = np.zeros((len(blocks), len(classes)))
    for row, block in enumerate(blocks):
        for frame in block:
            for name in labels[frame]:
                counts[row, column[name]] += 1
    names = list(ratios)
    if guard:
        frames = [frame for block in blocks for frame in block]
        if frames != sorted(frames):
            raise ValueError("區塊必須依編號排序")
        block_of = np.array([row for row, block in enumerate(blocks) for _ in block])
        frame_counts = np.zeros((len(frames), len(classes)))
        for index, frame in enumerate(frames):
            for name in labels[frame]:
                frame_counts[index, column[name]] += 1

        def score(candidate: list[str]) -> float:
            split_index = np.array([names.index(name) for name in candidate])
            return _guarded_deviation(
                split_index[block_of], frame_counts, len(names), names.index(protected), guard
            )
    else:

        def score(candidate: list[str]) -> float:
            return _class_deviation(candidate, counts, ratios)

    first, *others = ratios
    base: list[str] = []
    for split in others:
        base += [split] * round(ratios[split] * len(blocks))
    base += [first] * (len(blocks) - len(base))
    rng = np.random.default_rng(seed)
    best: list[str] = []
    best_score = float("inf")
    for _ in range(trials):
        candidate = [str(v) for v in rng.permutation(base)]
        value = score(candidate)
        if value < best_score:
            best, best_score = candidate, value
    return best, best_score


def guard_frames(split_of: Mapping[int, str], protected: str, guard: int) -> set[int]:
    """Frames of other splits that sit next to the protected split.

    Distance is counted in positions of the sorted id list, so it also works
    when ids step by two.

    Args:
        split_of: Frame id to split name.
        protected: Split that must stay untouched, normally ``test``.
        guard: Number of positions on each side.

    Returns:
        excluded: Ids to leave out of every split.
    """
    ordered = sorted(split_of)
    inside = np.array([i for i, frame in enumerate(ordered) if split_of[frame] == protected], dtype=np.int64)
    return {
        frame
        for position, frame in enumerate(ordered)
        if split_of[frame] != protected and within_guard(position, inside, guard)
    }
