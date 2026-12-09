import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal

acc = torch.accelerator.current_accelerator()
device = acc.type if acc is not None else "cpu"
print(f"using {device} device")


class VAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 400,
        latent_dim: int = 20,
        likelihood_type: Literal["gaussian", "bernoulli"] = "gaussian",
    ):
        super(VAE, self).__init__()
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
        self.linear_dencode = nn.Linear(latent_dim, hidden_dim)  # first linear
        
        self.linear_likelihood = nn.Linear(
            hidden_dim, input_dim
        )  # map to likelihood params
        
    def encode(self, x:Tensor):
        h = F.relu(self.linear_encode(x))
        return self.linear_mu(h), self.linear_logvar(h)
    
    def decode(self, z:Tensor):
        h = F.relu(self.linear_encode(z))
        if self.likelihood_type == "gaussian":
            return self.linear_likelihood(h)
        elif self.likelihood_type == "bernoulli":
            return torch.sigmoid(self.linear_likelihood(h))
        
    def sample(self, mu: Tensor, logvar:Tensor):
        """sample from guassian posterior of z with reparamatrization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.rand_like(std)
        return mu + eps * std
    
    def forward(self, x: Tensor):
        mu, logvar = self.encode(x)
        z = self.sample(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

