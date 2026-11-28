"""ROD ego-vehicle templates: every listed frame has one, and each sits on its side of the image."""

import numpy as np
import pytest

from rmvaes.datasets import manifest as lists
from rmvaes.datasets.rod import RAW_HEIGHT, RAW_WIDTH
from rmvaes.datasets.rod_ego import EGO_TEMPLATES, ego_mask, ego_template
from rmvaes.paths import SPLITS_DIR


def test_every_listed_frame_has_a_template():
    splits = lists.load(SPLITS_DIR / "rod.json")["splits"]
    for name in ("tune", "test"):
        found = {ego_template(entry["id"]) for entry in splits[name]}
        assert found == set(EGO_TEMPLATES)


def test_test_split_switches_side_once():
    assert ego_template("day-01544") == "day-right"
    assert ego_template("day-01545") == "day-left"
    assert ego_template("night-06010") == "night-right"


@pytest.mark.parametrize("frame_id", ["day-02000", "dusk-00001", "day-x"])
def test_unknown_frames_are_errors(frame_id):
    with pytest.raises(ValueError):
        ego_template(frame_id)


@pytest.mark.parametrize("name", sorted(EGO_TEMPLATES))
def test_masks_touch_their_side_and_bottom_only(name):
    mask = ego_mask(name)
    assert mask.shape == (RAW_HEIGHT, RAW_WIDTH) and mask.dtype == bool
    assert mask[-1].any() and not mask[0, RAW_WIDTH // 2]
    left, right = mask[:, : RAW_WIDTH // 2].sum(), mask[:, RAW_WIDTH // 2 :].sum()
    assert (left > 0) != (right > 0)
    assert ("left" in name) == (left > 0)
    assert 0.02 < mask.mean() < 0.2
    small = ego_mask(name, 58, 90)
    assert small.shape == (58, 90) and np.array_equal(small[:, :45].any(), mask[:, : RAW_WIDTH // 2].any())
