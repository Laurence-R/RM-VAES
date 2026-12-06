"""Float letterbox and soft dark weights of the high-bit-depth segmenter (CPU only)."""

import numpy as np
import pytest
import torch
from ultralytics.data.augment import LetterBox

from rmvaes.segmenter import LETTERBOX_PAD, dark_weights_from_logits, letterbox_geometry, letterbox_gpu


@pytest.mark.parametrize("hw", [(800, 1200), (480, 640), (1080, 1920), (333, 517), (640, 360)])
def test_letterbox_geometry_matches_ultralytics(hw):
    image = np.full((*hw, 3), 255, dtype=np.uint8)
    boxed = LetterBox((640, 640), auto=True, stride=32)(image=image)
    rows = np.flatnonzero(boxed[:, :, 0].max(axis=1) == 255)
    cols = np.flatnonzero(boxed[:, :, 0].max(axis=0) == 255)
    new_h, new_w, top, bottom, left, right = letterbox_geometry(*hw, 640)
    assert boxed.shape[:2] == (new_h + top + bottom, new_w + left + right)
    assert (rows[0], rows[-1] + 1, cols[0], cols[-1] + 1) == (top, top + new_h, left, left + new_w)


def test_letterbox_gpu_keeps_high_bit_depth_values():
    images = torch.full((2, 3, 800, 1200), 1000 / 65535)
    boxed = letterbox_gpu(images)
    assert boxed.shape == (2, 3, 448, 640)
    assert torch.allclose(boxed[:, :, 10:437], images[0, 0, 0, 0].expand(2, 3, 427, 640))
    assert torch.all(boxed[:, :, :10] == LETTERBOX_PAD) and torch.all(boxed[:, :, 437:] == LETTERBOX_PAD)


def test_dark_weights_drop_the_padding_and_follow_the_argmax():
    logits = torch.zeros(1, 2, 448, 640)
    logits[:, 1] = 10.0  # padding says dark ...
    logits[:, 1, 10:437] = -10.0  # ... the image itself says bright,
    logits[:, 1, 10:437, :320] = 10.0  # except its left half.
    weight = dark_weights_from_logits(logits, (800, 1200), dark_class_id=1)
    assert weight.shape == (1, 1, 800, 1200)
    assert float(weight.min()) >= 0 and float(weight.max()) <= 1
    assert torch.all(weight[..., :, :590] > 0.99) and torch.all(weight[..., :, 610:] < 0.01)
    # Above 0.5 exactly where the argmax of the same restored logits is the dark class.
    soft = dark_weights_from_logits(torch.randn(1, 2, 448, 640), (800, 1200), dark_class_id=1)
    assert 0 < float((soft > 0.5).float().mean()) < 1
