import os

import pytest
import torch

from decision_model.checkpoint import CheckpointManager, assert_same_split


def _build():
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return model, opt, sched


def _step(model, opt, sched):
    loss = model(torch.randn(8, 4)).pow(2).mean()  # consumes torch RNG
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()


def _state(model, opt, sched):
    return {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
    }


def test_exact_resume_matches_uninterrupted_run(tmp_path):
    torch.manual_seed(0)
    model, opt, sched = _build()
    for _ in range(3):
        _step(model, opt, sched)

    mgr = CheckpointManager(tmp_path, "exp")
    mgr.save_checkpoint(_state(model, opt, sched), step=3, is_best=True)

    for _ in range(2):
        _step(model, opt, sched)
    reference = {k: v.clone() for k, v in model.state_dict().items()}

    model2, opt2, sched2 = _build()
    ckpt = mgr.load()
    model2.load_state_dict(ckpt["model"])
    opt2.load_state_dict(ckpt["optimizer"])
    sched2.load_state_dict(ckpt["scheduler"])
    assert ckpt["step"] == 3
    for _ in range(2):
        _step(model2, opt2, sched2)

    for name, ref in reference.items():
        assert torch.equal(ref, model2.state_dict()[name]), name


def test_latest_step_and_best_files_written(tmp_path):
    model, opt, sched = _build()
    mgr = CheckpointManager(tmp_path, "exp")
    written = mgr.save_checkpoint(_state(model, opt, sched), step=5, is_best=False)
    assert set(written) == {"latest", "step"}
    mgr.save_checkpoint(_state(model, opt, sched), step=6, is_best=True)
    assert (tmp_path / "exp" / "best.pt").exists()


def test_prune_keeps_only_recent_step_checkpoints(tmp_path):
    model, opt, sched = _build()
    mgr = CheckpointManager(tmp_path, "exp")
    mgr.keep_last_steps = 2
    for step in (1000, 2000, 3000, 4000):
        mgr.save_checkpoint(_state(model, opt, sched), step=step)
    names = sorted(p.name for p in (tmp_path / "exp").glob("step_*.pt"))
    assert names == ["step_3000.pt", "step_4000.pt"]


def test_failed_write_leaves_previous_checkpoint_intact(tmp_path, monkeypatch):
    model, opt, sched = _build()
    mgr = CheckpointManager(tmp_path, "exp")
    mgr.save_checkpoint(_state(model, opt, sched), step=1)
    original = mgr.path("latest.pt").read_bytes()

    def boom(src, dst):
        raise OSError("simulated crash during rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        mgr.save_checkpoint(_state(model, opt, sched), step=2)
    monkeypatch.undo()

    assert mgr.path("latest.pt").read_bytes() == original
    assert [p for p in mgr.dir.iterdir() if p.suffix == ".tmp"] == []


def test_format_version_mismatch_is_rejected(tmp_path):
    mgr = CheckpointManager(tmp_path, "exp")
    mgr.dir.mkdir(parents=True)
    torch.save({"format_version": 999, "rng": None}, mgr.path("latest.pt"))
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        mgr.load()


def test_resume_rejects_changed_split():
    saved = {"seed": 42, "val_frac": 0.05, "val_indices_sha256": "aaa"}
    changed = {"seed": 42, "val_frac": 0.05, "val_indices_sha256": "bbb"}
    assert_same_split(saved, saved)
    with pytest.raises(ValueError, match="split changed"):
        assert_same_split(saved, changed)
