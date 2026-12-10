import torch
from torch.utils.data import DataLoader
from torch.optim import Optimizer, Adam
from tqdm.auto import tqdm

from vae.loss_function import LossFunction, default_loss
from vae.data_loader import load_data
from vae.model import VAE
from tokenizer import get_embeddings
from utils import _check_embeddings

from config import data_config, train_config


def _run_epoch(
    loader: DataLoader,
    model: VAE,
    optimizer: Optimizer | None,
    loss_fn: LossFunction,
    training: bool,
    epoch: int,
) -> tuple[VAE, Optimizer, float]:
    model.train()
    total_loss = 0.0
    sample_count = 0

    phase = "Train" if training else "Validation"
    with tqdm(
        total=len(loader),
        desc=f"{phase}|{epoch}/{train_config.epochs}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for batch in loader:
            texts = batch["text"]
            embeds: list = get_embeddings(texts)
            _check_embeddings(texts, embeds, input_dim=model.input_dim)

            if training and optimizer is None:
                optimizer = Adam(model.parameters(), lr=train_config.lr)

            with torch.set_grad_enabled(training):
                rescon, mu, log_var = model(embeds)
                loss = loss_fn(model, rescon, embeds, mu, log_var)
                if loss.ndim != 0:
                    raise ValueError(
                        "[train][loss_fn] loss fn must return scalar tensor"
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("[train][loss] Got Inifinite loss")

                if training:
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
    return model, optimizer, total_loss / sample_count


def train(loss_fn: LossFunction) -> None:
    torch.manual_seed(train_config.seed)
    device = train_config.device
    model: VAE | None = None
    optimizer: Optimizer | None = None
    history: list[dict[str, float]] = []
    start_epoch = 1

    if train_config.resume_from is not None:
        checkpoint = torch.load(
            train_config.resume_from, map_location=device, weights_only=False
        )
        model = VAE(**checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer = Adam(model.parameters(), lr=train_config.lr)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["epoch"]) + 1

    data = load_data()
    # TODO: continue
    pass


## legacy
# def train(
#     epoch: int,
#     model: VAE,
#     train_loader: DataLoader,
#     optimizer: torch.optim.Optimizer,
#     device: str = device,
# ):
#     model.train()
#     train_loss = 0
#     likelihood_type = model.likelihood_type

#     for batch_idx, (data, _) in enumerate(train_loader):
#         data = data.to(device).view(-1, model.input_dim)
#         optimizer.zero_grad()
#         recon_batch, mu, logvar = model(data)
#         loss = loss_function(recon_batch, data, mu, logvar, likelihood_type)
#         loss.backward()
#         train_loss += loss.item()
#         optimizer.step()
