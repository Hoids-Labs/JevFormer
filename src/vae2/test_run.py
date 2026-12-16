"""
Manual playground to load a trained vae2 run and test a single prompt.

Usage:
  uv run python -m vae2.test_run --run-num 1 --p "What is kinematics?"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests
import torch
import torch.nn.functional as F

from vae2.config import Config, resolve_device
from vae2.config import config as default_config
from vae2.model import MaskedLatentVAE
from vae2.train import to_chunks

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "mxbai-embed-large:latest"
EMBED_TIMEOUT = 120


def embed_prompt(prompt: str) -> torch.Tensor:
    res = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "input": [prompt]},
        timeout=EMBED_TIMEOUT,
    )
    res.raise_for_status()
    vec = res.json().get("embeddings")
    if not vec or len(vec) != 1:
        raise ValueError(f"Expected 1 embedding, got {len(vec) if vec else 0}")
    return torch.tensor(vec, dtype=torch.float32)


def load_run(run_dir: Path, device: torch.device):
    cfg = Config.model_validate_json((run_dir / "config.json").read_text())
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    model = MaskedLatentVAE(cfg, ckpt["chunk_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    norm_path = run_dir / "norm.pt"
    if norm_path.is_file():
        norm = torch.load(norm_path, map_location="cpu", weights_only=True)
        mean, std = norm["mean"], norm["std"]
    else:
        mean, std = None, None
    return cfg, model, mean, std


@torch.no_grad()
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Playground to test a vae2 run on a single prompt."
    )
    ap.add_argument(
        "--run-num",
        type=int,
        required=True,
        help="run number (loads <out_dir>/run_<N>)",
    )
    ap.add_argument("--p", type=str, required=True, help="prompt text to test")
    ap.add_argument(
        "--t", type=float, default=0.5, help="masking corruption level t in (0, 1]"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if not (0.0 < args.t <= 1.0):
        raise ValueError("t must be in (0, 1]")

    run_dir = Path(default_config.out_dir) / f"run_{args.run_num}"
    device = resolve_device()
    cfg, model, mean, std = load_run(run_dir, device)

    raw = embed_prompt(args.p)
    x = raw if mean is None else (raw - mean) / std
    x_chunks = to_chunks(x, cfg.seq_len).to(device)

    torch.manual_seed(args.seed)
    t_tensor = torch.full((1,), args.t, device=device)
    kl, r = model(x_chunks, t_tensor, per_sample=True)

    pred = model.reconstruct(x_chunks).cpu().reshape(1, -1)
    if mean is not None:
        pred = pred * std + mean
    cos = float(F.cosine_similarity(pred, raw, dim=-1).item())

    print(f"Pred       : {pred}")
    print(f"run        : {run_dir} ({device})")
    print(f"prompt     : {args.p}")
    print(f"t          : {args.t:.2f}")
    print(f"KL         : {float(kl.item()):.4f}")
    print(f"R          : {float(r.item()):.4f}")
    print(f"recon_cos  : {cos:.4f}")


if __name__ == "__main__":
    main()
