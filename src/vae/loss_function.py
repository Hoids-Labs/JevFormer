from typing import Literal
from collections.abc import Callable
import torch
import torch.nn.functional as F
from torch import Tensor

from vae.model import VAE

LossFunction = Callable[[VAE, Tensor, Tensor, Tensor, Tensor], Tensor]

def loss_function(
    recon_x: Tensor,
    x: Tensor,
    mu: Tensor,
    logs_var: Tensor,
    likelihood_type: Literal["gaussian", "bernoulli"] = "gaussian",
    beta: float = 1.0,
):
    if likelihood_type == "gaussian":
        recon_loss = F.mse_loss(recon_x, x, reduction="sum")
    elif likelihood_type == "bernoulli":
        recon_loss = F.binary_cross_entropy(recon_x, x, reduction="sum")
    else:
        raise ValueError(f"invalid likelihood: {likelihood_type}")

    # KL Divergence between posterior and prior
    KLD = -0.5 * torch.sum(1 + logs_var - mu.pow(2) - logs_var.exp())
    return recon_loss + beta * KLD


def default_loss(config,  )