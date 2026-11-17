"""Page payload helpers."""

from showcase.common.payload import first_media, tally, timing_line
from showcase.lod.present import _featured, higher_flags, metric_rows


def test_featured_prefers_readable_scenes_with_biggest_gain():
    def case(gt, baseline, ours):
        return {"found": {"gt": gt, "baseline": baseline, "ours": ours}}

    cases = [case(30, 10, 20), case(5, 1, 4), case(5, 0, 2), case(5, 3, 3), case(8, 0, 3)]
    # crowded scene (index 0) has the largest gain but is listed after readable ones;
    # no gain (index 3) is never listed; equal gain prefers the lower baseline.
    assert _featured(cases) == [4, 1, 2, 0]


def test_higher_flags_marks_unique_best_only():
    assert higher_flags(0.1, 0.3, 0.2) == [False, True, False]
    assert higher_flags(0.3, 0.3, 0.2) == [False, False, False]
    assert higher_flags(None, None, 0.2) == [False, False, False]


def test_metric_rows_delta_is_ours_minus_sci():
    rows = metric_rows({"map50_left": 0.5, "map50_sci": 0.55, "map50_right": 0.6, "latency": {"p50_ms": 12.5}})
    map50 = next(row for row in rows if row["label"] == "mAP50")
    assert [cell["text"] for cell in map50["cells"]] == ["50.0%", "55.0%", "60.0%"]
    assert map50["delta"] == "+5.0%"
    fps = rows[-1]
    assert fps["cells"][2]["text"] == "80.0"


def test_small_helpers():
    assert first_media({"a": None, "b": "images/x.jpg"}, "a", "b") == "/media/images/x.jpg"
    assert tally([{"cls": "motorcycle"}, {"cls": "car"}, {"cls": "motorcycle"}])["items"][0] == {
        "name": "motorbike",
        "count": 2,
    }
    assert tally([{"cls": "motorcycle"}], map_names=False)["items"][0]["name"] == "motorcycle"
    assert timing_line(None) == "處理時間：—　　FPS：—"
    assert timing_line(20) == "處理時間：20.0 ms　　FPS：50.0"
