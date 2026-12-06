"""Object-mask assembly of the protector (#57), on CPU with synthetic engine outputs."""

import json

import pytest
import torch

from rmvaes.protector import _OUTSIDE, frame_detections, load_protector, object_logits
from rmvaes.segmenter import letterbox_geometry

FRAME = (800, 1200)
LETTER = (448, 640)


def _candidates(rows):
    """Engine rows ``[x1, y1, x2, y2, conf, cls, c0, c1]`` with two prototype channels."""
    return torch.tensor(rows, dtype=torch.float32)


def _protos(h=112, w=160):
    """Channel 0 is +5 everywhere, channel 1 is −5 everywhere."""
    return torch.stack([torch.full((h, w), 5.0), torch.full((h, w), -5.0)])


def test_letterbox_of_the_lod_frame_is_what_the_tests_assume():
    new_h, new_w, top, bottom, left, right = letterbox_geometry(*FRAME)
    assert (new_h + top + bottom, new_w + left + right) == LETTER


def test_mask_stays_inside_the_box_of_a_kept_candidate():
    # Box in letterbox pixels: x 160..320, y 104..224, which is frame x 300..600, y 176..401
    # (the 800-row frame fills 427 letterbox rows below a 10-row pad).
    rows = _candidates([[160, 104, 320, 224, 0.9, 2, 1.0, 0.0], [0, 0, 0, 0, 0.0, 0, 0.0, 0.0]])
    mask = object_logits(rows, _protos(), LETTER, FRAME, conf=0.1)[0, 0].sigmoid()
    assert mask.shape == FRAME
    assert mask[190:390, 310:590].min() > 0.99
    assert mask[:170].max() == 0 and mask[408:].max() == 0
    assert mask[:, :295].max() == 0 and mask[:, 605:].max() == 0


def test_candidates_at_or_below_the_threshold_and_negative_logits_add_nothing():
    rows = _candidates([
        [160, 104, 320, 224, 0.1, 2, 1.0, 0.0],  # not above the threshold
        [400, 104, 500, 224, 0.9, 2, 0.0, 1.0],  # kept, but its mask logit is −5
    ])
    logits = object_logits(rows, _protos(), LETTER, FRAME, conf=0.1)
    assert logits.max() < 0
    assert logits[0, 0, :, :700].max() == _OUTSIDE


def test_only_the_first_candidates_are_considered():
    rows = _candidates([[0, 0, 0, 0, 0.0, 0, 0.0, 0.0], [160, 104, 320, 224, 0.9, 2, 1.0, 0.0]])
    assert object_logits(rows, _protos(), LETTER, FRAME, conf=0.1, max_objects=1).max() == _OUTSIDE
    assert object_logits(rows, _protos(), LETTER, FRAME, conf=0.1, max_objects=2).max() > 0


def test_frame_detections_undo_the_letterbox():
    new_h, new_w, top, _bottom, left, _right = letterbox_geometry(*FRAME)
    rows = _candidates([[left + 64, top + 32, left + 320, top + 160, 0.7, 5, 0.0, 0.0]])
    box = frame_detections(rows, FRAME)[0]
    sx, sy = FRAME[1] / new_w, FRAME[0] / new_h
    assert box[:4].tolist() == pytest.approx([64 * sx, 32 * sy, 320 * sx, 160 * sy])
    assert box[4:].tolist() == pytest.approx([0.7, 5.0])


def _fake_engine(path, metadata):
    header = json.dumps(metadata).encode()
    path.write_bytes(len(header).to_bytes(4, "little") + header + b"\0" * 16)


def test_load_protector_needs_an_end_to_end_segmentation_engine(tmp_path):
    weights = tmp_path / "seg.pt"
    with pytest.raises(FileNotFoundError):
        load_protector(weights)
    _fake_engine(weights.with_suffix(".engine"), {"task": "segment", "end2end": False, "names": {"0": "person"}})
    with pytest.raises(ValueError):
        load_protector(weights)
    _fake_engine(weights.with_suffix(".engine"), {"task": "segment", "end2end": True, "names": {"0": "person", "2": "car"}})
    protector = load_protector(weights, conf=0.3)
    assert protector.names == {0: "person", 2: "car"} and protector.conf == 0.3
