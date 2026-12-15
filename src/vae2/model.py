from __future__ import annotations

import torch
from torch import nn

from vae2.config import Config


def attention_mask(seq_len: int, mode: str) -> torch.Tensor | None:
    """Additive mask: 0 = attend, -inf = blocked. Mirrors causalMask in the Lean file."""
    if mode == "bidirectional":
        return None
    if mode == "causal":
        return torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
    raise ValueError(f"unknown attention mode: {mode}")


def kl_per_token(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """(1/2) sum_i (mu_i^2 + sigma_i^2 - 1 - log sigma_i^2). Mirrors klDiagGaussian. Shape (B, L)."""
    return 0.5 * (mu**2 + logvar.exp() - 1.0 - logvar).sum(dim=-1)


def _stack(d_model: int, n_heads: int, n_layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model,
        n_heads,
        dim_feedforward=4 * d_model,
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)


class Encoder(nn.Module):
    """q(z_i | x): per-chunk mu and logvar, with the configured attention mask."""

    def __init__(self, cfg: Config, chunk_dim: int):
        super().__init__()
        self.proj = nn.Linear(chunk_dim, cfg.d_model)
        self.pos = nn.Parameter(torch.randn(1, cfg.seq_len, cfg.d_model) * 0.02)
        self.body = _stack(cfg.d_model, cfg.n_heads, cfg.n_layers)
        self.head = nn.Linear(cfg.d_model, 2 * cfg.latent_dim)
        self.register_buffer(
            "attn_mask", attention_mask(cfg.seq_len, cfg.attention), persistent=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, chunk_dim)
        h = self.body(self.proj(x) + self.pos, mask=self.attn_mask)
        mu, logvar = self.head(h).chunk(2, dim=-1)
        return mu, logvar


class Decoder(nn.Module):
    """p(x | x_masked, z). Always bidirectional, since masked diffusion needs context on both sides."""

    def __init__(self, cfg: Config, chunk_dim: int):
        super().__init__()
        self.proj = nn.Linear(chunk_dim, cfg.d_model)
        self.mask_emb = nn.Parameter(torch.zeros(cfg.d_model))
        self.z_in = nn.Linear(cfg.latent_dim, cfg.d_model)
        self.pos = nn.Parameter(torch.randn(1, cfg.seq_len, cfg.d_model) * 0.02)
        self.body = _stack(cfg.d_model, cfg.n_heads, cfg.n_layers)
        self.head = nn.Linear(cfg.d_model, chunk_dim)

    def forward(
        self, x_in: torch.Tensor, masked: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        h = self.proj(x_in)
        h = torch.where(masked[..., None], self.mask_emb, h)
        h = h + self.z_in(z) + self.pos
        return self.head(self.body(h))


class MaskedLatentVAE(nn.Module):
    def __init__(self, cfg: Config, chunk_dim: int):
        super().__init__()
        self.encoder = Encoder(cfg, chunk_dim)
        self.decoder = Decoder(cfg, chunk_dim)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, per_sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, L, chunk_dim) standardized embedding chunks; t: (B,) in (0, 1].
        Returns (KL, R) as scalars (or (B,) tensors if per_sample=True):
          KL = mean over batch and chunks of the per-chunk closed-form KL
          R  = mean over batch of (1/t) * (mean over masked chunks of per-chunk MSE)
        """
        B, L, _ = x.shape
        mu, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)  # reparameterization

        # each chunk masked with prob t, since alpha(t) = 1 - t
        masked = torch.rand(B, L, device=x.device) < t[:, None]
        x_in = x.masked_fill(masked[..., None], 0.0)

        pred = self.decoder(x_in, masked, z)
        mse = ((pred - x) ** 2).mean(dim=-1)  # (B, L), Gaussian NLL up to constants
        rec = (mse * masked.float()).mean(dim=1)  # (B,)
        R_per_sample = rec / t  # weight 1/t
        kl_per_sample = kl_per_token(mu, logvar).mean(dim=1)

        if per_sample:
            return kl_per_sample, R_per_sample
        return kl_per_sample.mean(), R_per_sample.mean()

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Unmasked deterministic reconstruction using posterior mean z = mu."""
        mu, _ = self.encoder(x)
        masked = torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)
        return self.decoder(x, masked, mu)
