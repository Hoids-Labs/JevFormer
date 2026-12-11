from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from vae.config import train_config
from vae.model import VAE

LossFunction = Callable[[VAE, Tensor, Tensor, Tensor, Tensor], Tensor]


def loss_function(
    recon_x: Tensor,
    x: Tensor,
    mu: Tensor,
    log_var: Tensor,
    likelihood_type: Literal["gaussian", "bernoulli"] = "gaussian",
    beta: float = 1.0,
) -> Tensor:
    if likelihood_type == "gaussian":
        recon_loss = F.mse_loss(recon_x, x, reduction="sum")
    elif likelihood_type == "bernoulli":
        recon_loss = F.binary_cross_entropy(recon_x, x, reduction="sum")
    else:
        raise ValueError(f"invalid likelihood: {likelihood_type}")

    # KL Divergence between posterior and prior: D_KL(q(z|x) || p(z))
    kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon_loss + beta * kld


def default_loss(
    model: VAE,
    recon_x: Tensor,
    x: Tensor,
    mu: Tensor,
    log_var: Tensor,
) -> Tensor:
    return loss_function(
        recon_x=recon_x,
        x=x,
        mu=mu,
        log_var=log_var,
        likelihood_type=model.likelihood_type,
        beta=train_config.beta,
    )