import pytest
import torch

from decision_model.curriculum import Curriculum
from decision_model.masking import sample_mask
from decision_model.train import epoch_batches

STAGES = [0.10, 0.25, 0.50, 0.75, 0.95, 1.0]


def make(**kw):
    args = {"stages": STAGES, "advance_threshold": 0.8, "max_steps_per_stage": 100}
    args.update(kw)
    return Curriculum(**args)


def test_advances_when_threshold_reached():
    c = make()
    assert not c.maybe_advance(0.79)
    assert c.stage == 0
    assert c.maybe_advance(0.80)
    assert c.stage == 1 and c.steps_in_stage == 0


def test_advances_on_step_cap_as_backstop():
    c = make(max_steps_per_stage=3)
    for _ in range(3):
        c.step()
    assert c.maybe_advance(0.0)
    assert c.stage == 1


def test_never_advances_past_final_stage():
    c = make(stage=len(STAGES) - 1)
    assert c.is_final
    assert not c.maybe_advance(1.0)
    assert c.stage == len(STAGES) - 1


def test_ratios_only_come_from_reached_stages():
    c = make(stage=0)
    assert {round(r, 4) for r in c.sample_ratios(200).tolist()} == {0.10}
    c.stage = 2
    assert {round(r, 4) for r in c.sample_ratios(500).tolist()} <= {0.10, 0.25, 0.50}


def test_earlier_stages_remain_in_the_mix():
    c = make(stage=3)
    seen = {round(r, 4) for r in c.sample_ratios(2000).tolist()}
    assert {0.10, 0.25, 0.50, 0.75} <= seen


def test_state_roundtrip():
    c = make()
    c.stage, c.steps_in_stage = 3, 42
    fresh = make()
    fresh.load_state_dict(c.state_dict())
    assert (fresh.stage, fresh.steps_in_stage) == (3, 42)


@pytest.mark.parametrize(
    "bad",
    [
        [0.5, 0.25, 1.0],  # not increasing
        [0.1, 0.5],  # does not end at 1.0
        [0.0, 1.0],  # zero ratio
    ],
)
def test_invalid_stages_rejected(bad):
    with pytest.raises(ValueError):
        make(stages=bad)


def test_per_example_ratios_are_respected():
    labels = torch.randint(1, 100, (4, 10))
    ratios = torch.tensor([0.0, 0.5, 1.0, 0.2])
    m = sample_mask(labels, ratios)
    assert m.sum(1).tolist() == [1, 5, 10, 2]


def test_epoch_batches_cover_each_index_once_and_are_reproducible():
    a = epoch_batches(23, epoch=0, batch_size=4, seed=7)
    b = epoch_batches(23, epoch=0, batch_size=4, seed=7)
    assert a == b
    flat = [i for batch in a for i in batch]
    assert sorted(flat) == list(range(23))
    assert epoch_batches(23, epoch=1, batch_size=4, seed=7) != a
