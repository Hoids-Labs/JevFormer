from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from tqdm import tqdm

from vae2.config import Config, resolve_device
from vae2.data import load_splits, standardize
from vae2.helpers.plotting import linegraph
from vae2.model import MaskedLatentVAE
from vae2.utils import resolve_run_dir

HIST_KEYS = ("C", "lam", "train_J", "train_KL", "train_R", "val_J", "val_KL", "val_R")


def constraint_target(cfg: Config, epoch: int) -> float:
    """C(e) = C_final + (C0 - C_final) * exp(-e / tau).  Lean: expSchedule."""
    return cfg.C_final + (cfg.C0 - cfg.C_final) * math.exp(-epoch / cfg.tau)


def multiplier_update(eta: float, R: float, C: float, lam: float) -> float:
    """Projected ascent: max(0, lam + eta * (R - C)).  Lean: multiplierUpdate."""
    return max(0.0, lam + eta * (R - C))


def sample_t(cfg: Config, batch_size: int, device: torch.device) -> torch.Tensor:
    """t ~ U[t_eps, 1]."""
    u = torch.rand(batch_size, device=device)
    return cfg.t_eps + (1.0 - cfg.t_eps) * u


def to_chunks(x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """(N, D) -> (N, seq_len, D // seq_len)."""
    n, d = x.shape
    if d % seq_len != 0:
        raise ValueError(f"embedding dim {d} is not divisible by seq_len {seq_len}")
    return x.reshape(n, seq_len, d // seq_len)


@torch.no_grad()
def evaluate(model, cfg, x, lam, C, device, seed):
    """Fixed-seed validation pass, so epochs are comparable."""
    model.eval()
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        kl_sum, R_sum = 0.0, 0.0
        for start in range(0, x.shape[0], cfg.batch_size):
            xb = x[start : start + cfg.batch_size].to(device)
            t = sample_t(cfg, xb.shape[0], device)
            kl, R = model(xb, t)
            kl_sum += kl.item() * xb.shape[0]
            R_sum += R.item() * xb.shape[0]
    n = x.shape[0]
    KL, R = kl_sum / n, R_sum / n
    return KL + lam * (R - C), KL, R


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def save_checkpoint(
    path: Path,
    model: MaskedLatentVAE,
    opt: torch.optim.Optimizer,
    chunk_dim: int,
    epoch: int,
    lam: float,
    history: dict[str, list[float]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "optimizer": opt.state_dict(),
        "chunk_dim": chunk_dim,
        "epoch": epoch,
        "lam": lam,
        "history": history,
    }
    torch.save(payload, path)


def save_plots(hist: dict[str, list[float]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    linegraph(
        series=[
            ("train", hist["train_J"], "#e74c3c"),
            ("val", hist["val_J"], "#3498db"),
        ],
        filename=str(out / "loss.svg"),
        title="Training Loss",
        x_label="Epoch",
        y_label="Loss",
        show_markers=True,
        marker_labels=True,
        marker_label_every=3,
        marker_label_rotation=-90,
        marker_label_dx=0.0,
        marker_label_dy=-8.0,
    )
    linegraph(
        series=[
            ("R (train)", hist["train_R"], "#2ecc71"),
            ("C target", hist["C"], "#9b59b6"),
        ],
        filename=str(out / "constraint.svg"),
        title="Reconstruction vs. Constraint Target",
        x_label="Epoch",
        y_label="R / C",
        show_markers=True,
        marker_labels=False,
    )
    linegraph(
        series=[("lambda", hist["lam"], "#f39c12")],
        filename=str(out / "lambda.svg"),
        title="Lagrange Multiplier",
        x_label="Epoch",
        y_label="lambda",
        show_markers=True,
        marker_labels=False,
    )


def train(
    cfg: Config,
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    out_dir: Path | None = None,
    resume_ckpt: Path | None = None,
) -> dict[str, list[float]]:
    """
    train_x, val_x: (N, D) float tensors, already standardized.
    out_dir: if given, writes checkpoints, history.json, plots, and model.pt.
    """
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    device = resolve_device(cfg.device)

    train_c = to_chunks(train_x, cfg.seq_len)
    val_c = to_chunks(val_x, cfg.seq_len)
    chunk_dim = train_c.shape[-1]
    n = train_c.shape[0]

    model = MaskedLatentVAE(cfg, chunk_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    lam, r_smooth = 0.0, None
    hist: dict[str, list[float]] = {k: [] for k in HIST_KEYS}
    start_epoch = 0

    if resume_ckpt is not None:
        print(f"[train] Resuming from checkpoint: {resume_ckpt}")
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        lam = float(ckpt["lam"])
        start_epoch = int(ckpt["epoch"]) + 1
        if ckpt.get("history") is not None:
            hist = {k: list(v) for k, v in ckpt["history"].items()}

    if start_epoch >= cfg.epochs:
        print(
            f"[train] Checkpoint is already at epoch {start_epoch - 1} "
            f"(target epochs={cfg.epochs}). Nothing to run."
        )
        return hist

    epoch_bar = tqdm(range(start_epoch, cfg.epochs), desc="epochs", unit="epoch")
    for epoch in epoch_bar:
        C = constraint_target(cfg, epoch)
        model.train()
        perm = torch.randperm(n, generator=gen)
        J_s, KL_s, R_s = [], [], []

        batch_bar = tqdm(
            range(0, n, cfg.batch_size),
            desc=f"  train {epoch}",
            unit="batch",
            leave=False,
        )
        for start in batch_bar:
            x = train_c[perm[start : start + cfg.batch_size]].to(device)
            t = sample_t(cfg, x.shape[0], device)
            kl, R = model(x, t)
            J = kl + lam * (R - C)  # Lagrangian: L_KL + lambda * (R - C)

            opt.zero_grad(set_to_none=True)
            J.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            R_val = R.item()
            r_smooth = (
                R_val
                if r_smooth is None
                else cfg.r_smoothing * r_smooth + (1.0 - cfg.r_smoothing) * R_val
            )
            if cfg.lambda_update == "step":
                lam = multiplier_update(cfg.eta, r_smooth, C, lam)

            J_s.append(J.item())
            KL_s.append(kl.item())
            R_s.append(R_val)
            batch_bar.set_postfix(
                J=f"{J_s[-1]:.3f}", R=f"{R_val:.3f}", lam=f"{lam:.3f}"
            )
        batch_bar.close()

        train_R = _mean(R_s)
        if cfg.lambda_update == "epoch":
            lam = multiplier_update(cfg.eta, train_R, C, lam)

        val_J, val_KL, val_R = evaluate(
            model, cfg, val_c, lam, C, device, seed=cfg.seed + epoch
        )

        if not (math.isfinite(val_J) and all(math.isfinite(j) for j in J_s)):
            raise RuntimeError(f"non-finite loss at epoch {epoch}")

        values = (C, lam, _mean(J_s), _mean(KL_s), train_R, val_J, val_KL, val_R)
        for k, v in zip(HIST_KEYS, values):
            hist[k].append(float(v))

        epoch_bar.set_postfix(
            C=f"{C:.3f}",
            lam=f"{lam:.3f}",
            train_J=f"{hist['train_J'][-1]:.3f}",
            val_J=f"{val_J:.3f}",
            R=f"{train_R:.3f}",
        )

        is_last = epoch == cfg.epochs - 1
        if out_dir is not None and (
            (epoch + 1) % cfg.checkpoint_every_epoch == 0 or is_last
        ):
            save_checkpoint(
                out_dir / "latest.pt", model, opt, chunk_dim, epoch, lam, hist
            )
            save_checkpoint(
                out_dir / f"epoch_{epoch:03d}.pt",
                model,
                opt,
                chunk_dim,
                epoch,
                lam,
                hist,
            )
            (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
            save_plots(hist, out_dir)
            tqdm.write(f"checkpoint saved at epoch {epoch}")

    epoch_bar.close()

    if out_dir is not None:
        # final weights in the format test_run.load_run expects
        save_checkpoint(
            out_dir / "model.pt", model, opt, chunk_dim, cfg.epochs - 1, lam, hist
        )

    return hist


def main(
    cfg: Config | None = None,
    data: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, list[float]]:
    """data: optional (train, val) tensors for tests; None loads precomputed embeddings."""
    cfg = cfg or Config()
    run_dir, ckpt_path = resolve_run_dir(cfg.out_dir, cfg.resume_from)
    print(f"[train] Saving checkpoints to: {run_dir}")
    (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2))

    train_x, val_x = data if data is not None else load_splits(cfg)
    if cfg.standardize:
        train_x, val_x, mean, std = standardize(train_x, val_x)
        torch.save({"mean": mean, "std": std}, run_dir / "norm.pt")

    return train(cfg, train_x, val_x, out_dir=run_dir, resume_ckpt=ckpt_path)


if __name__ == "__main__":
    main()
