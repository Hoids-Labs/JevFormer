import re
from pathlib import Path

import torch

from vae.config import train_config
from vae.helpers.plotting import linegraph
from vae.model import VAE


def _check_embeddings(
    texts: list[str],
    vectors: list[list[float]] | None,
    input_dim: int,
) -> bool:
    if not vectors:
        raise ValueError(f"[train] embeddings not created for {texts}")
    if len(vectors) != len(texts):
        raise ValueError(f"[train] Some vectors couldn't be generated for {texts}")

    dim = len(vectors[0])
    if dim == 0 or any(len(vector) != dim for vector in vectors):
        raise ValueError("[tokenizer] vectors of inconsistent dims")
    if input_dim != dim:
        raise ValueError(f"Embedding dim changed from {input_dim} to {dim}")

    vectors = torch.as_tensor(vectors, dtype=torch.float32, device=train_config.device)
    if vectors.shape != (len(texts), dim):
        raise ValueError("expected flat embedding vectors")


def _resolve_run_dir(
    checkpoint_root: Path, resume_from: Path | None
) -> tuple[Path, Path | None]:
    """
    Returns (run_dir, resolved_checkpoint_file).
    - If resume_from is None: creates checkpoints/run_<next_num>.
    - If resume_from points to a run directory: uses <resume_from>/latest.pt.
    - If resume_from points to a .pt file: uses its parent directory as run_dir.
    """
    if resume_from is not None:
        resolved = resume_from.resolve()
        if resolved.is_dir():
            ckpt_file = resolved / "latest.pt"
            if not ckpt_file.is_file():
                raise FileNotFoundError(f"[train] No latest.pt found inside {resolved}")
            return resolved, ckpt_file

        if resolved.is_file():
            return resolved.parent, resolved

        raise FileNotFoundError(f"[train] Checkpoint path not found: {resolved}")

    if not checkpoint_root.is_dir():
        checkpoint_root.mkdir(parents=True, exist_ok=True)

    existing_nums: list[int] = []
    for entry in checkpoint_root.iterdir():
        if entry.is_dir():
            match = re.fullmatch(r"run_(\d+)", entry.name)
            if match:
                existing_nums.append(int(match.group(1)))

    next_run = max(existing_nums, default=0) + 1
    run_dir = checkpoint_root / f"run_{next_run}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, None


def _save_checkpoint(
    run_dir: Path,
    epoch: int,
    model: VAE,
    optimizer: torch.optim.Optimizer,
    history: list[dict[str, float]],
    checkpoint_every_epoch: int | None = 1,
) -> None:
    payload = {
        "epoch": epoch,
        "run_dir": str(run_dir),
        "model_config": {
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
            "latent_dim": model.latent_dim,
            "likelihood_type": model.likelihood_type,
        },
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
    }

    # Always update latest.pt in checkpoints/run_<run_num>/
    torch.save(payload, run_dir / "latest.pt")

    if checkpoint_every_epoch is not None and epoch % checkpoint_every_epoch == 0:
        torch.save(payload, run_dir / f"{train_config.checkpoint_name}_{epoch}.pt")


def _plot_history(
    history: list[dict[str, float]],
    out_path: Path,
    *,
    title: str = "Training Loss",
    x_label: str = "Epoch",
    y_label: str = "Loss",
) -> Path:
    """Render train/val loss curves from the training history dict list."""
    if not history:
        raise ValueError("history is empty — nothing to plot")

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]

    series: list[tuple[str, list[float], str]] = [
        ("train", train_loss, "#e74c3c"),
    ]
    if "val_loss" in history[0]:
        val_loss = [h["val_loss"] for h in history]
        series.append(("val", val_loss, "#3498db"))

    linegraph(
        x=epochs,
        series=[("train", train_loss, "#e74c3c"), ("val", val_loss, "#3498db")],
        filename=out_path,
        title="Training Loss",
        x_label="Epoch",
        y_label="Loss",
        show_markers=True,
        marker_labels=True,
        marker_label_every=1,
        marker_label_rotation=-90,  # vertical
        marker_label_dx=0.0,
        marker_label_dy=-8.0,
    )

    return out_path
