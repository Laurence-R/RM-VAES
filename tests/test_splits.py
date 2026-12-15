"""Split rules, list serialization, and the invariants of any committed list."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from rmvaes.datasets import manifest as lists
from rmvaes.datasets.scenes import adjacent_similarity, block_mean, normalize_thumbnails
from rmvaes.datasets.splits import (
    assign_blocks,
    chunk,
    group_by_offset,
    guard_frames,
    pick_tuning_blocks,
    within_guard,
)
from rmvaes.paths import SPLITS_DIR


def test_within_guard_is_inclusive_on_both_sides():
    protected = np.array([100, 101, 102])
    assert within_guard(90, protected, 10)
    assert within_guard(112, protected, 10)
    assert not within_guard(89, protected, 10)
    assert not within_guard(113, protected, 10)
    assert not within_guard(5, np.array([], dtype=np.int64), 10)


def test_tuning_blocks_are_consecutive_spread_and_reproducible():
    eligible = list(range(0, 500)) + list(range(800, 1300))
    runs = pick_tuning_blocks(eligible, blocks=5, length=20, seed=0)
    assert runs == pick_tuning_blocks(eligible[::-1], blocks=5, length=20, seed=0)
    assert all(len(r) == 20 and r[-1] - r[0] == 19 for r in runs)
    assert all(a[-1] < b[0] for a, b in zip(runs, runs[1:]))
    assert {n for r in runs for n in r} <= set(eligible)


def test_tuning_blocks_fail_when_no_run_fits():
    with pytest.raises(ValueError):
        pick_tuning_blocks(range(0, 100, 2), blocks=2, length=5, seed=0)


def test_group_and_chunk():
    assert group_by_offset([10, 11, 109, 110], 100) == {10: 0, 11: 0, 109: 0, 110: 1}
    assert chunk([5, 1, 3, 2, 4], 2) == [[1, 2], [3, 4], [5]]


def test_assign_blocks_keeps_requested_sizes_and_balances_classes():
    labels = {i: ["car"] if (i // 10) % 2 else ["bus"] for i in range(400)}
    blocks = chunk(labels, 10)
    ratios = {"train": 0.7, "val": 0.1, "test": 0.2}
    assignment, deviation = assign_blocks(blocks, labels, ratios, seed=0, trials=2000)
    assert (assignment, deviation) == assign_blocks(blocks, labels, ratios, seed=0, trials=2000)
    assert [assignment.count(name) for name in ratios] == [28, 4, 8]
    assert deviation < 0.01


def test_assign_blocks_rejects_bad_ratios():
    with pytest.raises(ValueError):
        assign_blocks([[1]], {1: ["car"]}, {"train": 0.5, "test": 0.4}, seed=0)


def test_guard_counts_positions_and_never_removes_the_protected_split():
    split_of = {i: ("test" if 20 <= i <= 28 else "train") for i in range(0, 60, 2)}
    excluded = guard_frames(split_of, "test", guard=2)
    assert excluded == {16, 18, 30, 32}


def test_thumbnail_similarity_ignores_exposure():
    rng = np.random.default_rng(0)
    scene = rng.random((116, 180)) * 1000 + 100
    other = rng.random((116, 180)) * 1000 + 100
    vectors = normalize_thumbnails(np.stack([block_mean(scene), block_mean(scene * 4), block_mean(other)]))
    same, different = adjacent_similarity(vectors)
    assert same > 0.9 > different
    with pytest.raises(ValueError):
        block_mean(np.zeros((10, 10)))


def test_manifest_round_trip_and_verify(tmp_path):
    data = tmp_path / "LOD" / "a.png"
    data.parent.mkdir()
    data.write_bytes(b"abc")
    document = {
        "dataset": "lod",
        "rules": {"seed": 0},
        "splits": {"test": [{"id": "a", "files": {"LOD/a.png": lists.file_sha256(data)}}]},
        "excluded": {"guard": []},
    }
    path = tmp_path / "lod.json"
    path.write_text(lists.dumps(document), encoding="utf-8")
    assert lists.load(path) == document
    assert lists.verify(document, tmp_path) == []
    data.write_bytes(b"abd")
    assert lists.verify(document, tmp_path) == ["內容不同：LOD/a.png"]
    data.unlink()
    assert lists.verify(document, tmp_path, split="test") == ["缺少檔案：LOD/a.png"]


# --- committed lists: no dataset needed, so these run in CI ---

COMMITTED = sorted(SPLITS_DIR.glob("*.json"))


@pytest.mark.parametrize("path", COMMITTED, ids=lambda p: p.stem)
def test_committed_list_is_well_formed(path):
    document = lists.load(path)
    assert path.read_text(encoding="utf-8") == lists.dumps(document)
    json.loads(path.read_text(encoding="utf-8"))
    ids = [e["id"] for entries in document["splits"].values() for e in entries]
    assert len(ids) == len(set(ids)), "同一張影像出現在兩個 split"
    assert not set(ids) & set().union(*document["excluded"].values())
    owner: dict[str, str] = {}
    for name, entries in document["splits"].items():
        assert entries
        for entry in entries:
            assert owner.setdefault(entry["group"], name) == name, "同一個 group 跨了 split"
            assert entry["files"]
            for relative, digest in entry["files"].items():
                assert not relative.startswith("/") and ":" not in relative and ".." not in relative
                assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_committed_lod_list_follows_its_rules():
    document = lists.load(SPLITS_DIR / "lod.json")
    split_of = {int(e["id"]): name for name, entries in document["splits"].items() for e in entries}
    # The whole release is used: 2230 short exposures with even numbers, none excluded.
    assert sorted(split_of) == list(range(2, 4461, 2))
    assert document["excluded"] == {}
    # Same sizes as the split used by RAW-Adapter and later LOD papers; val comes out of the 1800.
    assert {name: len(entries) for name, entries in document["splits"].items()} == {
        "train": 1600,
        "val": 200,
        "test": 430,
    }
    assert document["rules"]["tune_split"] == "val"
    groups: dict[str, list[int]] = {}
    for entries in document["splits"].values():
        for entry in entries:
            groups.setdefault(entry["group"], []).append(int(entry["id"]))
            stems = {path.rsplit("/", 1)[1].split(".")[0] for path in entry["files"]}
            assert stems == {entry["id"]} and len(entry["files"]) == 3
    assert all(len(ids) == 10 for ids in groups.values())



def test_committed_rod_list_follows_its_rules():
    document = lists.load(SPLITS_DIR / "rod.json")
    assert document["rules"]["tune_split"] == "val"
    numbers: dict[tuple[str, str], list[int]] = {}
    for name, entries in document["splits"].items():
        for entry in entries:
            condition, value = entry["id"].split("-")
            assert entry["condition"] == condition
            numbers.setdefault((name, condition), []).append(int(value))
            label, raw = sorted(entry["files"])
            # The official Valid set is the test set; train and val come from official Train.
            source = "01Valid" if name == "test" else "00Train"
            assert label.startswith(f"ROD/{source}-anno/") and raw.startswith(f"ROD/{source}-raws/")
            assert Path(label).stem == Path(raw).stem == entry["id"]
    sizes = {name: len(entries) for name, entries in document["splits"].items()}
    assert sizes == {"train": 14010, "val": 1579, "test": 4000}
    excluded = [frame for frames in document["excluded"].values() for frame in frames]
    assert sum(sizes.values()) + len(excluded) == 16089 + 4000
    for condition in ("day", "night"):
        train = np.array(sorted(numbers["train", condition]))
        val = np.array(sorted(numbers["val", condition]))
        test = np.array(sorted(numbers["test", condition]))
        assert len(test) == 2000
        # val holds the highest official Train numbers; train stays more than the guard away from val and test.
        assert train.max() < val.min()
        assert np.abs(train[:, None] - np.concatenate([val, test])[None, :]).min() > 100
