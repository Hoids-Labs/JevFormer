import torch
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from vae.config import train_config
from vae.data_loader import load_data, make_loader
from vae.loss_function import LossFunction, default_loss
from vae.model import VAE
from vae.tokenizer import get_embeddings
from vae.utils import (
    _check_embeddings,
    _plot_history,
    _resolve_run_dir,
    _save_checkpoint,
)


def _run_epoch(
    loader: DataLoader,
    model: VAE,
    optimizer: Optimizer | None,
    loss_fn: LossFunction,
    training: bool,
    epoch: int,
    device: str,
    beta: float,  # 3. Accept beta
) -> tuple[VAE, Optimizer | None, float]:
    model.train(training)
    total_loss = 0.0
    sample_count = 0

    phase = "Train" if training else "Validation"

    with tqdm(
        total=len(loader),
        desc=f"{phase}[{epoch}/{train_config.epochs}]",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for batch in loader:
            if "embeddings" in batch:
                # Precomputed path: Directly move to GPU
                embeds = batch["embeddings"].to(device, dtype=torch.float32)
                if embeds.shape[-1] != model.input_dim:
                    raise ValueError(
                        f"Embedding dim {embeds.shape[-1]} != model input_dim {model.input_dim}"
                    )
            else:
                # Fallback path: Compute on the fly (Raw text)
                texts = batch["text"]
                raw_embeds = get_embeddings(texts)
                _check_embeddings(texts, raw_embeds, input_dim=model.input_dim)
                embeds = torch.as_tensor(raw_embeds, device=device, dtype=torch.float32)

            # 1. Standardize inputs using model buffers
            embeds = model.normalize(embeds)

            if training and optimizer is None:
                optimizer = Adam(model.parameters(), lr=train_config.lr)

            with torch.set_grad_enabled(training):
                # Deterministic validation metric using mu directly
                if training:
                    rescon, mu, log_var = model(embeds)
                else:
                    mu, log_var = model.encode(embeds)
                    rescon = model.decode(mu)

                # Pass beta to loss function
                loss = loss_fn(model, rescon, embeds, mu, log_var, beta)

                if loss.ndim != 0:
                    raise ValueError(
                        "[train][loss_fn] loss fn must return scalar tensor"
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("[train][loss] Got Infinite loss")

                if training:
                    assert optimizer is not None
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

            batch_size = embeds.shape[0]
            total_loss += loss.detach().item() * batch_size
            sample_count += batch_size
            progress.set_postfix(
                loss=f"{total_loss / sample_count:.6f}",
                sample_count=sample_count,
                refresh=False,
            )
            progress.update(1)

    if sample_count == 0:
        raise ValueError(f"[train][{phase.lower()}] Loader yielded 0 samples")
    return model, optimizer, total_loss / sample_count


def train(loss_fn: LossFunction = default_loss) -> list[dict[str, float]]:
    print(f"using {train_config.device} device")
    torch.manual_seed(train_config.seed)
    device = train_config.device

    run_dir, ckpt_path = _resolve_run_dir(
        train_config.checkpoint_dir, train_config.resume_from
    )
    print(f"[train] Saving checkpoints to: {run_dir}")

    model: VAE | None = None
    optimizer: Optimizer | None = None
    history: list[dict[str, float]] = []
    start_epoch = 1

    if ckpt_path is not None:
        print(f"[train] Resuming from checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = VAE(**checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer = Adam(model.parameters(), lr=train_config.lr)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = list(checkpoint.get("history", []))
        start_epoch = int(checkpoint["epoch"]) + 1

    data = load_data()
    if "train" not in data:
        raise KeyError(
            "[train] Expected 'train' split in dataset returned by load_data()"
        )

    train_loader = make_loader(
        data["train"],
        batch_size=train_config.batch_size,
        max_samples=train_config.max_train_samples,
        shuffle=train_config.shuffle_train,
    )

    val_split = data.get("validation") or data.get("val") or data.get("test")
    val_loader = (
        make_loader(
            val_split,
            batch_size=train_config.batch_size,
            max_samples=train_config.max_val_samples,
            shuffle=False,
        )
        if val_split is not None
        else None
    )

    if model is None:
        # Infer input_dim from the first batch if not resuming from a checkpoint
        first_batch = next(iter(train_loader))
        if "embeddings" in first_batch:
            inferred_input_dim = first_batch["embeddings"].shape[-1]
        else:
            first_embeds = get_embeddings(first_batch["text"])
            inferred_input_dim = len(first_embeds[0])
            _check_embeddings(first_batch["text"], first_embeds, inferred_input_dim)

        model = VAE(
            input_dim=inferred_input_dim,
            hidden_dim=train_config.hidden_dim,
            latent_dim=train_config.latent_dim,
            likelihood_type=train_config.likelihood_type,
        ).to(device)

    # 1. Compute statistics over the training split (single pass with running sums)
    print("[train] Computing input statistics for normalization...")
    stats_count = 0
    sum_x = torch.zeros(model.input_dim, device=device)
    sum_sq_x = torch.zeros(model.input_dim, device=device)

    for batch in train_loader:
        if "embeddings" in batch:
            b_embeds = batch["embeddings"].to(device, dtype=torch.float32)
        else:
            b_texts = batch["text"]
            b_raw_embeds = get_embeddings(b_texts)
            b_embeds = torch.as_tensor(b_raw_embeds, device=device, dtype=torch.float32)

        b_size = b_embeds.shape[0]
        stats_count += b_size
        sum_x += b_embeds.sum(dim=0)
        sum_sq_x += (b_embeds**2).sum(dim=0)

    mean = sum_x / stats_count
    var = (sum_sq_x / stats_count) - (mean**2)
    std = torch.sqrt(torch.clamp(var, min=1e-6))

    model.x_mean.copy_(mean)
    model.x_std.copy_(std)
    print(
        f"[train] Input stats computed. Mean norm: {mean.norm():.4f}, Std norm: {std.norm():.4f}"
    )

    if optimizer is None:
        optimizer = Adam(model.parameters(), lr=train_config.lr)

    if start_epoch > train_config.epochs:
        print(
            f"[train] Checkpoint is already at epoch {start_epoch - 1} "
            f"(target epochs={train_config.epochs}). Nothing to run."
        )
        return history

    # 3. KL warmup setup
    warmup_epochs = getattr(train_config, "warmup_epochs", 5)

    for epoch in range(start_epoch, train_config.epochs + 1):
        # Ramp beta
        beta_t = min(1.0, epoch / warmup_epochs) * train_config.beta

        model, optimizer, train_loss = _run_epoch(
            loader=train_loader,
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            training=True,
            epoch=epoch,
            device=device,
            beta=beta_t,
        )

        epoch_metrics: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": train_loss,
        }

        if val_loader is not None:
            model, _, val_loss = _run_epoch(
                loader=val_loader,
                model=model,
                optimizer=None,
                loss_fn=loss_fn,
                training=False,
                epoch=epoch,
                device=device,
                beta=beta_t,
            )
            epoch_metrics["val_loss"] = val_loss

        history.append(epoch_metrics)

        _save_checkpoint(
            run_dir=run_dir,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            history=history,
            checkpoint_every_epoch=train_config.checkpoint_every_epoch,
        )

        _plot_history(history, run_dir / "loss.svg")

    _plot_history(history, run_dir / "loss.svg")

    return history
