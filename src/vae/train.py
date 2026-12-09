import torch
from torch.utils.data import DataLoader
from vae.model import VAE
from vae.loss_function import loss_function

acc = torch.accelerator.current_accelerator()
device = acc.type if acc is not None else "cpu"
print(f"using {device} device")


def train(
    epoch: int,
    model: VAE,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str = device,
):
    model.train()
    train_loss = 0
    likelihood_type = model.likelihood_type
    
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device).view(-1, model.input_dim)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data)
        loss = loss_function(recon_batch, data, mu, logvar, likelihood_type)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
