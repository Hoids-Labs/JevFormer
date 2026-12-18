from decision_model.curriculum import AdaptiveCurriculum
from decision_model.train import epoch_batches

WINDOW = 10


def make(**kw):
    args = {
        "min_ratio": 0.10,
        "max_ratio": 1.0,
        "initial_ratio": 0.10,
        "step_size": 0.05,
        "window": WINDOW,
        "plateau_rel": 0.01,
        "plateau_patience": 2,
        "regress_rel": 0.05,
    }
    args.update(kw)
    return AdaptiveCurriculum(**args)


def feed(c, losses):
    """Feed a sequence of per-step losses; return the list of events that fired."""
    return [e for e in (c.update(x) for x in losses) if e is not None]


def test_plateau_raises_ratio():
    c = make()
    events = feed(c, [2.0] * WINDOW * 3)  # three flat windows; patience = 2
    assert events == ["up"]
    assert abs(c.ratio - 0.15) < 1e-9


def test_steadily_improving_loss_does_not_raise():
    c = make()
    losses = []
    for w in range(6):
        losses += [2.0 - 0.2 * w] * WINDOW  # each window is 10% better than the last
    assert feed(c, losses) == []
    assert c.ratio == 0.10


def test_regression_lowers_ratio():
    c = make(initial_ratio=0.30)
    events = feed(
        c, [2.0] * WINDOW + [2.3] * WINDOW
    )  # second window is 15% above baseline
    assert events == ["down"]
    assert abs(c.ratio - 0.25) < 1e-9


def test_ratio_is_capped_at_max_and_floored_at_min():
    c = make(initial_ratio=0.95, max_ratio=1.0, step_size=0.10)
    feed(c, [2.0] * WINDOW * 5)
    assert c.ratio == 1.0
    assert feed(c, [2.0] * WINDOW * 5) == []  # no further raises at max

    c = make(initial_ratio=0.10, min_ratio=0.10, step_size=0.10)
    feed(c, [2.0] * WINDOW)
    feed(c, [5.0] * WINDOW)  # regression at min ratio must not go lower
    assert c.ratio == 0.10


def test_baseline_resets_after_change():
    c = make()
    feed(c, [2.0] * WINDOW * 3)  # triggers "up"
    assert c.baseline is None and c.prev_mean is None and c.plateau_count == 0


def test_sample_ratios_stay_within_reached_range():
    c = make(initial_ratio=0.30)
    r = c.sample_ratios(2000)
    assert r.min() >= 0.10 and r.max() <= 0.30
    assert r.min() < 0.12 and r.max() > 0.28  # both ends are reached


def test_state_roundtrip():
    c = make()
    feed(c, [2.0] * WINDOW * 2 + [1.9] * 4)
    fresh = make()
    fresh.load_state_dict(c.state_dict())
    assert fresh.state_dict() == c.state_dict()


def test_epoch_batches_cover_each_index_once_and_are_reproducible():
    a = epoch_batches(23, epoch=0, batch_size=4, seed=7)
    assert a == epoch_batches(23, epoch=0, batch_size=4, seed=7)
    assert sorted(i for b in a for i in b) == list(range(23))
    assert epoch_batches(23, epoch=1, batch_size=4, seed=7) != a
