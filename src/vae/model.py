import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vae.config import LikelihoodType


class VAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 400,
        latent_dim: int = 20,
        likelihood_type: LikelihoodType = "gaussian",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.likelihood_type = likelihood_type

        # Encoder layers
        self.linear_encode = nn.Linear(input_dim, hidden_dim)  # 1st linear
        self.linear_mu = nn.Linear(hidden_dim, latent_dim)  # mean of latent space
        self.linear_logvar = nn.Linear(
            hidden_dim, latent_dim
        )  # log variance of latent space

        # Decoder layers
        self.linear_decode = nn.Linear(latent_dim, hidden_dim)  # first linear
        self.linear_likelihood = nn.Linear(
            hidden_dim, input_dim
        )  # map to likelihood params

        # 1. Standardize inputs: store statistics as buffers
        self.register_buffer("x_mean", torch.zeros(input_dim))
        self.register_buffer("x_std", torch.ones(input_dim))

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.x_mean) / self.x_std

    def denormalize(self, x: Tensor) -> Tensor:
        return x * self.x_std + self.x_mean

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = F.relu(self.linear_encode(x))
        return self.linear_mu(h), self.linear_logvar(h)

    def decode(self, z: Tensor) -> Tensor:
        h = F.relu(self.linear_decode(z))
        if self.likelihood_type == "gaussian":
            return self.linear_likelihood(h)
        if self.likelihood_type == "bernoulli":
            return torch.sigmoid(self.linear_likelihood(h))
        raise ValueError(f"Unknown likelihood_type: {self.likelihood_type}")

    def sample(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """sample from guassian posterior of z with reparamatrization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(x)
        z = self.sample(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
