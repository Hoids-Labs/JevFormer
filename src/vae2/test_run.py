"""
Evaluate a trained vae2 run on a list of text prompts.

Usage:
  uv run python -m vae2.test_run --run-num 1 --prompts prompts.txt

prompts.txt: one prompt per line, or a .json file containing a list of strings.
Requires Ollama running with the same embedding model used by precompute_embeddings.py.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import requests
import torch
import torch.nn.functional as F

from vae2.config import Config, resolve_device
from vae2.config import config as default_config
from vae2.model import MaskedLatentVAE
from vae2.train import constraint_target, to_chunks

# must match vae/config.py (embed_config) so prompts land in the training space
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "mxbai-embed-large:latest"
EMBED_BATCH = 32
EMBED_TIMEOUT = 120

DEFAULT_TS = (0.1, 0.3, 0.5, 0.7, 0.9)


def load_prompts(path: Path) -> list[str]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text())
        if not isinstance(raw, list):
            raise ValueError(f"{path}: expected a JSON list of strings")
    else:
        raw = path.read_text().splitlines()
    prompts = [p.strip() for p in raw if isinstance(p, str) and p.strip()]
    if not prompts:
        raise ValueError(f"{path}: no prompts found")
    return prompts


def embed_prompts(prompts: list[str]) -> torch.Tensor:
    out: list[list[float]] = []
    for start in range(0, len(prompts), EMBED_BATCH):
        batch = prompts[start : start + EMBED_BATCH]
        res = requests.post(
            OLLAMA_EMBED_URL,
            json={"model": EMBED_MODEL, "input": batch},
            timeout=EMBED_TIMEOUT,
        )
        res.raise_for_status()
        vec = res.json().get("embeddings")
        if not vec or len(vec) != len(batch):
            raise ValueError(
                f"Expected {len(batch)} embeddings, got {len(vec) if vec else 0}"
            )
        out.extend(vec)
    return torch.tensor(out, dtype=torch.float32)


def load_run(run_dir: Path, device: torch.device):
    """Rebuild the model from config.json + model.pt, plus the normalization stats."""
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
        mean, std = None, None  # run was trained with standardize=False
    return cfg, model, mean, std


@torch.no_grad()
def eval_masked(model, x_chunks, t_value, seed, device, batch_size):
    """Per-prompt KL and R at one corruption level t. Seeded for repeatability."""
    torch.manual_seed(seed)
    kl_all, R_all = [], []
    for start in range(0, x_chunks.shape[0], batch_size):
        xb = x_chunks[start : start + batch_size].to(device)
        t = torch.full((xb.shape[0],), t_value, device=device)
        kl, R = model(xb, t, per_sample=True)
        kl_all.append(kl.cpu())
        R_all.append(R.cpu())
    return torch.cat(kl_all), torch.cat(R_all)


@torch.no_grad()
def eval_reconstruction(model, x_chunks, raw, mean, std, device, batch_size):
    """Cosine similarity between the clean prompt embedding and its
    unmasked reconstruction, measured in the original (unstandardized) space."""
    cos_all = []
    for start in range(0, x_chunks.shape[0], batch_size):
        xb = x_chunks[start : start + batch_size].to(device)
        pred = model.reconstruct(xb).cpu().reshape(xb.shape[0], -1)
        if mean is not None:
            pred = pred * std + mean
        target = raw[start : start + batch_size]
        cos_all.append(F.cosine_similarity(pred, target, dim=-1))
    return torch.cat(cos_all)


def _stats(v: torch.Tensor) -> dict[str, float]:
    return {
        "mean": float(v.mean()),
        "std": float(v.std(unbiased=False)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Evaluate a vae2 run on text prompts.")
    ap.add_argument(
        "--run-num",
        type=int,
        required=True,
        help="run number (loads <out_dir>/run_<N>)",
    )
    ap.add_argument(
        "--prompts", type=Path, default=Path(__file__).resolve().parent / "prompts.txt"
    )
    ap.add_argument("--out", type=Path, default=None, help="default: <run-dir>/eval")
    ap.add_argument(
        "--ts",
        type=str,
        default=",".join(map(str, DEFAULT_TS)),
        help="comma-separated corruption levels t in (0, 1]",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    ts = [float(s) for s in args.ts.split(",")]
    if any(not (0.0 < t <= 1.0) for t in ts):
        raise ValueError("every t must be in (0, 1]")

    run_dir = Path(default_config.out_dir) / f"run_{args.run_num}"
    device = resolve_device(None)
    cfg, model, mean, std = load_run(run_dir, device)
    print(f"loaded {run_dir} on {device}")

    out_dir = args.out or (run_dir / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_prompts(args.prompts)
    print(f"{len(prompts)} prompts from {args.prompts}")

    raw = embed_prompts(prompts)
    expected_dim = model.encoder.proj.in_features * cfg.seq_len
    if raw.shape[1] != expected_dim:
        raise ValueError(
            f"embedding dim {raw.shape[1]} != training dim {expected_dim}; "
            "embed model or seq_len differs from training"
        )
    x = raw if mean is None else (raw - mean) / std
    x_chunks = to_chunks(x, cfg.seq_len)

    # final lambda and target, if the run recorded them
    hist_path = run_dir / "history.json"
    hist = json.loads(hist_path.read_text()) if hist_path.is_file() else None
    C_last = constraint_target(cfg, cfg.epochs - 1)
    lam_last = hist["lam"][-1] if hist else None

    kl_by_t, R_by_t = {}, {}
    for t in ts:
        kl, R = eval_masked(model, x_chunks, t, args.seed, device, args.batch_size)
        kl_by_t[t], R_by_t[t] = kl, R

    recon_cos = eval_reconstruction(
        model, x_chunks, raw, mean, std, device, args.batch_size
    )

    # per-prompt rows
    rows = []
    for i, prompt in enumerate(prompts):
        row = {"idx": i, "prompt": prompt, "recon_cos": float(recon_cos[i])}
        for t in ts:
            row[f"KL@{t}"] = float(kl_by_t[t][i])
            row[f"R@{t}"] = float(R_by_t[t][i])
            if lam_last is not None:
                row[f"J@{t}"] = float(
                    kl_by_t[t][i] + lam_last * (R_by_t[t][i] - C_last)
                )
        rows.append(row)

    # summary
    summary = {
        "n_prompts": len(prompts),
        "C_last": C_last,
        "lam_last": lam_last,
        "recon_cos": _stats(recon_cos),
        "by_t": {},
    }
    for t in ts:
        summary["by_t"][str(t)] = {
            "KL": _stats(kl_by_t[t]),
            "R": _stats(R_by_t[t]),
            "frac_R_below_C": float((R_by_t[t] <= C_last).float().mean()),
        }

    results = {"summary": summary, "rows": rows}
    (out_dir / "eval_results.json").write_text(json.dumps(results, indent=2))
    fieldnames = list(rows[0].keys())
    with (out_dir / "eval_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print_summary(summary, ts, rows)
    print(f"\nwrote {out_dir / 'eval_results.json'} and .csv")
    return results


def print_summary(summary: dict, ts: list[float], rows: list[dict]) -> None:
    print(f"\nC_last={summary['C_last']:.3f}  lambda_last={summary['lam_last']}")
    print(
        f"reconstruction cosine: mean={summary['recon_cos']['mean']:.4f} "
        f"min={summary['recon_cos']['min']:.4f}"
    )
    print(f"\n{'t':>6} {'KL mean':>10} {'R mean':>10} {'R std':>10} {'R<=C frac':>10}")
    for t in ts:
        s = summary["by_t"][str(t)]
        print(
            f"{t:>6.2f} {s['KL']['mean']:>10.4f} {s['R']['mean']:>10.4f} "
            f"{s['R']['std']:>10.4f} {s['frac_R_below_C']:>10.2f}"
        )

    # hardest prompts by mean R across all t
    def mean_R(row):
        return sum(row[f"R@{t}"] for t in ts) / len(ts)

    worst = sorted(rows, key=mean_R, reverse=True)[:5]
    print("\nhardest prompts (highest mean R):")
    for row in worst:
        print(f"  R={mean_R(row):.3f}  {row['prompt'][:80]}")


if __name__ == "__main__":
    main()
