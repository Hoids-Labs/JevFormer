import torch

from decision_model.data import IGNORE_INDEX
from decision_model.masking import mask_labels, sample_mask

L = 10


def _labels():
    lab = torch.randint(1, 100, (3, L))
    lab[0, 7:] = IGNORE_INDEX
    lab[1, 4:] = IGNORE_INDEX
    return lab


def test_mask_never_touches_padding():
    lab = _labels()
    for ratio in (0.1, 0.5, 1.0):
        m = sample_mask(lab, ratio)
        assert not m[lab == IGNORE_INDEX].any()


def test_mask_count_matches_ratio_and_is_at_least_one():
    lab = _labels()
    m = sample_mask(lab, 0.5)
    valid_counts = (lab != IGNORE_INDEX).sum(1)
    assert torch.equal(
        m.sum(1), (valid_counts.float() * 0.5).round().clamp(min=1).long()
    )
    assert (sample_mask(lab, 0.0).sum(1) == 1).all()  # clamp: at least one masked


def test_full_ratio_masks_every_real_token():
    lab = _labels()
    assert torch.equal(sample_mask(lab, 1.0), lab != IGNORE_INDEX)


def test_mask_labels_keeps_only_masked_targets():
    lab = _labels()
    m = sample_mask(lab, 0.3)
    out = mask_labels(lab, m)
    assert torch.equal(out[m], lab[m])
    assert (out[~m] == IGNORE_INDEX).all()
