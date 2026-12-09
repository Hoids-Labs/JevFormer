import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal

acc = torch.accelerator.current_accelerator()
device = acc.type if acc is not None else "cpu"
print(f"using {device} device")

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
    
    # KL Divergence bw posterior and prior
    KLD = -0.5 * torch.sum(1 + logs_var - mu.pow(2) - logs_var.exp())
    
    return recon_loss + beta * KLD