import json
from pathlib import Path

import torch
from torchinfo import summary  # noqa: F401

from vae.config import device, encoder_checkpoint_dir
from vae.model import VAE
from vae.tokenizer import get_embeddings
from vae.utils import _check_embeddings


def load_model(ckpt_path: Path, device: str = device) -> VAE:
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_cfg = checkpoint.get("model_config")
    model = VAE(**model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def run(model: VAE, prompt: str) -> dict[str, torch.Tensor]:
    texts = [prompt]
    raw_embeds = get_embeddings(texts)
    _check_embeddings(texts, raw_embeds, input_dim=model.input_dim)

    x = torch.as_tensor(raw_embeds, device=device, dtype=torch.float32)
    with torch.no_grad():
        mu, log_var = model.encode(x)
        z = model.sample(mu, log_var)
        recon_x = model.decode(z)

    # print(f"Prompt     : {prompt}")
    # print(f"x shape    : {tuple(x.shape)}")
    # print(f"mu shape   : {tuple(mu.shape)} | norm: {mu.norm().item():.6f}")
    # print(f"log_var    : {tuple(log_var.shape)} | mean: {log_var.mean().item():.6f}")
    # print(f"z shape    : {tuple(z.shape)} | norm: {z.norm().item():.6f}")
    # print(f"recon_x    : {tuple(recon_x.shape)} | norm: {recon_x.norm().item():.6f}")
    # print(f"mu values  : {mu.squeeze(0).cpu().tolist()}")

    return json.dumps(
        {
            "prompt": prompt,
            "x": x,
            "mu": mu,
            "log_var": log_var,
            "z": z,
            "recon_x": recon_x,
            "extras": {
                "x_shape": tuple(x.shape),
                "mu": {"shape": tuple(mu.shape), "norm": f"{mu.norm().item():.6f}"},
                "log_var": {
                    "shape": tuple(log_var.shape),
                    "mean": f"{log_var.mean().item():.6f}",
                },
                "z": {"shape": tuple(z.shape), "norm": f"{z.norm().item():.6f}"},
                "recon_x": {
                    "shape": tuple(recon_x.shape),
                    "norm": f"{recon_x.norm().item():.6f}",
                },
            },
        },
        indent=2,
        default=str,
    )


if __name__ == "__main__":
    RUN_NUM = 5
    cp_path = encoder_checkpoint_dir / f"run_{RUN_NUM}" / "latest.pt"

    if not cp_path.exists() or not cp_path.is_file():
        raise f"[ERROR] This checkpoint path does NOT exists\n ({cp_path}) -- NOT FOUND"
    model = load_model(cp_path)
    # print(model)
    # summary(model)

    print(65 * "=")
    # res: dict[str, str] = run(model, prompt="Capital of France is")
    # print(res)
    prompts = [
        "Capital of France is",
        "The mitochondria is",
        "def fib(n):",
        "Paris is known for",
        "2 + 2 equals",
        "what is kinematics",
        "Rain hammered against the tin roof while the old radio crackled with static from a distant station.",
        "Honestly, I thought the movie was way too long, though the ending surprised me!",
        '{"event": "user_signup", "status": 201, "region": "eu-west-1", "retries": 0}',
        "SELECT user_id, COUNT(*) FROM orders WHERE created_at >= '2026-01-01' GROUP BY user_id;",
        "Summarize the key trade-offs between eventual consistency and strong consistency in distributed databases.",
        "La lluvia en Sevilla es una maravilla, pero hoy hace demasiado calor.",
        "Error 504: Gateway Timeout at /api/v2/checkout (upstream 10.0.4.12:8080 after 3000ms)",
        "42",
    ]
    xs = torch.as_tensor(get_embeddings(prompts), device=device, dtype=torch.float32)
    with torch.no_grad():
        mu, log_var = model.encode(xs)
    print("mean std of mu across prompts:", mu.std(dim=0).mean().item())
    print("mean posterior variance:", log_var.exp().mean().item())

    print("std of x across prompts:", xs.std(dim=0).mean().item())
    print("mean |x| per dim:", xs.abs().mean().item())
