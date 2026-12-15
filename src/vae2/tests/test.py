from __future__ import annotations

import itertools
import math
import random

import pytest
import torch
from pydantic import ValidationError

from vae2.config import Config
from vae2.data import load_splits, standardize
from vae2.model import MaskedLatentVAE, attention_mask, kl_per_token
from vae2.train import (
    constraint_target,
    main,
    multiplier_update,
    sample_t,
    to_chunks,
    train,
)

CPU = torch.device("cpu")


def make_cfg(**overrides) -> Config:
    base = {
        "seq_len": 8,
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 1,
        "latent_dim": 4,
        "epochs": 2,
        "batch_size": 16,
        "max_train_samples": 64,
        "max_val_samples": 32,
    }
    base.update(overrides)
    return Config(**base)


def fake_splits(D: int = 64, n_train: int = 64, n_val: int = 32):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n_train, D, generator=g), torch.randn(n_val, D, generator=g)


# ---- config (mirrors the Lean hypotheses) ----


@pytest.mark.parametrize(
    "overrides",
    [
        {"eta": 0.0},
        {"tau": 0.0},
        {"C0": 1.5, "C_final": 1.5},
        {"t_eps": 1.0},
        {"t_eps": 0.0},
        {"d_model": 15, "n_heads": 2},
        {"seq_len": 0},
    ],
)
def test_config_rejects_invalid(overrides):
    with pytest.raises(ValidationError):
        make_cfg(**overrides)


# ---- data ----


def test_to_chunks_requires_divisibility():
    x = torch.randn(3, 12)
    assert to_chunks(x, 4).shape == (3, 4, 3)
    with pytest.raises(ValueError):
        to_chunks(x, 5)


def test_standardize_uses_train_stats():
    tr, va = fake_splits()
    tr_s, _va_s, _, _ = standardize(tr, va)
    assert torch.allclose(tr_s.mean(dim=0), torch.zeros(tr.shape[1]), atol=1e-5)
    assert torch.allclose(tr_s.std(dim=0), torch.ones(tr.shape[1]), atol=1e-3)


def test_real_embeddings_load():
    cfg = make_cfg(max_train_samples=100, max_val_samples=20)
    tr, va = load_splits(cfg)
    assert tr.ndim == 2 and va.ndim == 2
    assert tr.shape[1] == va.shape[1]
    assert tr.shape[1] % cfg.seq_len == 0


# ---- KL (Lean: klDiagGaussian_nonneg, klDiagGaussian_eq_zero_iff) ----


def test_kl_nonnegative_and_zero_at_standard():
    torch.manual_seed(0)
    mu = torch.randn(100, 5)
    logvar = torch.randn(100, 5) * 2
    assert (kl_per_token(mu, logvar) >= -1e-6).all()
    zero = kl_per_token(torch.zeros(3, 4), torch.zeros(3, 4))
    assert torch.allclose(zero, torch.zeros(3))


# ---- schedule (Lean: expSchedule_initial, _strictAnti, _limit) ----


def test_schedule_decreasing_and_converges():
    cfg = make_cfg(C0=3.0, C_final=1.0, tau=2.0)
    vals = [constraint_target(cfg, e) for e in range(50)]
    assert vals[0] == pytest.approx(cfg.C0)
    assert all(a > b for a, b in itertools.pairwise(vals))
    assert vals[-1] == pytest.approx(cfg.C_final, abs=1e-6)


# ---- multiplier (Lean: multiplier_at_most_prev_of_le, stays_zero, increases) ----


def test_multiplier_basic_cases():
    assert multiplier_update(0.1, R=1.0, C=2.0, lam=0.0) == 0.0
    assert multiplier_update(0.1, R=3.0, C=2.0, lam=0.5) > 0.5
    assert multiplier_update(0.1, R=2.0, C=2.0, lam=0.5) == pytest.approx(0.5)


def test_multiplier_nonincreasing_when_feasible():
    rng = random.Random(0)
    for _ in range(1000):
        C = rng.uniform(-5, 5)
        R = C - rng.uniform(0, 5)
        lam = rng.uniform(0, 5)
        eta = rng.uniform(1e-4, 1.0)
        assert multiplier_update(eta, R, C, lam) <= lam + 1e-12
        assert multiplier_update(eta, R, C, lam) >= 0.0


# ---- attention mask (Lean: causalMask lemmas, masked softmax) ----


def test_causal_mask_blocks_future_after_softmax():
    T = 5
    m = attention_mask(T, "causal")
    upper = torch.triu(torch.ones(T, T), diagonal=1).bool()
    assert torch.isneginf(m[upper]).all()
    assert (m[~upper] == 0).all()
    w = (torch.randn(T, T) + m).softmax(dim=-1)
    assert (w[upper] == 0).all()
    assert torch.allclose(w.sum(dim=-1), torch.ones(T))


def test_bidirectional_mask_is_none():
    assert attention_mask(5, "bidirectional") is None


# ---- reconstruction weight (Lean: inv_t_le_inv_eps) ----


def test_sampled_t_in_range_and_weight_bounded():
    cfg = make_cfg(t_eps=0.1)
    t = sample_t(cfg, 10_000, CPU)
    assert t.min() >= 0.1 - 1e-6 and t.max() <= 1.0 + 1e-6
    assert (1.0 / t).max() <= 1.0 / 0.1 + 1e-4


# ---- model ----


@pytest.mark.parametrize("mode", ["bidirectional", "causal"])
def test_model_forward_backward(mode):
    torch.manual_seed(0)
    cfg = make_cfg(attention=mode)
    model = MaskedLatentVAE(cfg, chunk_dim=8)
    x = torch.randn(4, cfg.seq_len, 8)
    t = sample_t(cfg, 4, CPU)
    kl, R = model(x, t)
    assert torch.isfinite(kl) and torch.isfinite(R)
    assert kl.item() >= -1e-6 and R.item() >= 0.0
    (kl + R).backward()


# ---- end-to-end ----


def test_train_smoke():
    cfg = make_cfg()
    tr, va = fake_splits()
    hist = train(cfg, tr, va)
    assert len(hist["train_J"]) == cfg.epochs
    for k, vals in hist.items():
        assert all(math.isfinite(v) for v in vals), k
    assert all(lam >= 0.0 for lam in hist["lam"])


def test_main_writes_outputs(tmp_path):
    cfg = make_cfg(out_dir=str(tmp_path))
    main(cfg, data=fake_splits())
    for name in (
        "config.json",
        "history.json",
        "norm.pt",
        "loss.svg",
        "constraint.svg",
        "lambda.svg",
    ):
        assert (tmp_path / name).exists(), name
