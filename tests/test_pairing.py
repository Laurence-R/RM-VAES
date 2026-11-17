"""LOD ldr-dark / raw-dark pairing by leading number."""

from pathlib import Path

from showcase.lod.pairing import pair_folders, pair_key


def _touch(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")


def test_pair_key_uses_leading_number():
    assert pair_key(Path("1032_JPG.rf.abc123.jpg")) == "1032"
    assert pair_key(Path("1032.png")) == "1032"
    assert pair_key(Path("night.png")) == "night"


def test_pairs_sorted_numerically(tmp_path):
    _touch(tmp_path / "ldr", "10_JPG.rf.x.jpg", "2_JPG.rf.y.jpg", "notes.txt")
    _touch(tmp_path / "raw", "10.png", "2.png")
    pairs, problems = pair_folders(tmp_path / "ldr", tmp_path / "raw")
    assert problems == []
    assert [key for key, _ldr, _raw in pairs] == ["2", "10"]


def test_reports_unpaired_and_duplicates(tmp_path):
    _touch(tmp_path / "ldr", "1_a.jpg", "1_b.jpg", "3.jpg")
    _touch(tmp_path / "raw", "1.png", "4.png")
    pairs, problems = pair_folders(tmp_path / "ldr", tmp_path / "raw")
    assert [key for key, _ldr, _raw in pairs] == ["1"]
    assert any("編號重複" in p for p in problems)
    assert any("只有 ldr-dark" in p for p in problems)
    assert any("只有 raw-dark" in p for p in problems)
