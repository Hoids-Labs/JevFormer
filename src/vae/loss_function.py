from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from vae.config import LikelihoodType, train_config
from vae.model import VAE

LossFunction = Callable[[VAE, Tensor, Tensor, Tensor, Tensor, float], Tensor]


def loss_function(
    recon_x: Tensor,
    x: Tensor,
    mu: Tensor,
    log_var: Tensor,
    likelihood_type: LikelihoodType = "gaussian",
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
    beta: float = 1.0,  # 3. Accept beta from training loop
) -> Tensor:
    if train_config.loss_type == "default":
        return compute_vae_loss(
            model=model,
            recon_x=recon_x,
            x=x,
            mu=mu,
            log_var=log_var,
            likelihood_type=train_config.likelihood_type,
            beta=beta,
            cosine_weight=0.0,
            diversity_weight=0.0,
            free_bits=0.0,  # 2. Disabled diversity
        )
    if train_config.loss_type == "cosine_anti_collapse":
        return compute_vae_loss(
            model=model,
            recon_x=recon_x,
            x=x,
            mu=mu,
            log_var=log_var,
            likelihood_type=train_config.likelihood_type,
            beta=beta,
            cosine_weight=train_config.cosine_weight,
            diversity_weight=0.0,  # 2. Disabled diversity
            free_bits=train_config.free_bits,
        )
    if train_config.loss_type == "kl_only":
        log_var_clamped = torch.clamp(log_var, min=-10.0, max=10.0)
        kld = -0.5 * torch.sum(
            1.0 + log_var_clamped - mu.pow(2) - log_var_clamped.exp()
        )
        return beta * kld

    raise ValueError(f"Unsupported loss_type: {train_config.loss_type}")


def _latent_diversity_loss(z: Tensor, eps: float = 1e-4) -> Tensor:
    """Penalizes collapse of latent codes z within a batch toward a single point/subspace."""
    if z.shape[0] < 2:
        return z.new_tensor(0.0)
    # Encourage per-dimension std across the batch to stay above a small floor
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return F.relu(0.5 - std).mean()


def compute_vae_loss(
    model: VAE,
    recon_x: Tensor,
    x: Tensor,
    mu: Tensor,
    log_var: Tensor,
    likelihood_type: LikelihoodType = "gaussian",
    beta: float = 1.0,
    cosine_weight: float = 0.5,
    diversity_weight: float = 0.0,  # 2. Default to 0.0
    free_bits: float = 0.0,
) -> Tensor:
    # 1. Primary reconstruction loss
    if likelihood_type == "gaussian":
        recon_loss = F.mse_loss(recon_x, x, reduction="sum")
        cos_loss = (1.0 - F.cosine_similarity(recon_x, x, dim=-1)).sum()
        recon_total = recon_loss + cosine_weight * cos_loss
    elif likelihood_type == "bernoulli":
        recon_total = F.binary_cross_entropy(recon_x, x, reduction="sum")
    else:
        raise ValueError(f"invalid likelihood: {likelihood_type}")

    # 2. KL divergence (with optional per-dimension free bits)
    log_var_clamped = torch.clamp(log_var, min=-10.0, max=10.0)
    kl_per_dim = -0.5 * (1.0 + log_var_clamped - mu.pow(2) - log_var_clamped.exp())
    if free_bits > 0.0:
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kld = kl_per_dim.sum()

    # 3. Anti-collapse diversity term across batch embeddings
    z_approx = mu + torch.exp(0.5 * log_var_clamped)
    diversity_loss = _latent_diversity_loss(z_approx) * x.shape[0]

    return recon_total + beta * kld + diversity_weight * diversity_loss
