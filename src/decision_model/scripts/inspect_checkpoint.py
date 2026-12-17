"""Read-only check of a checkpoint while training runs.

Usage:
  python -m decision_model.inspect_checkpoint
  python -m decision_model.inspect_checkpoint --ckpt checkpoints/phase1_baseline/latest.pt --samples 3
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from torch.utils.data import default_collate
from transformers import T5TokenizerFast

from decision_model.config import (
    T5_EMBED_DIM,
    T5_MAX_LENGTH,
    T5_MODEL,
    checkpoint_config,
    data_config,
    split_config,
)
from decision_model.data import T5InversionDataset, make_train_val, split_fingerprint
from decision_model.masking import sample_mask
from decision_model.model import build_model
from decision_model.train import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt", default=None, help="Defaults to latest.pt for the experiment"
    )
    parser.add_argument(
        "--ratio", type=float, default=0.10, help="Masking ratio to evaluate at"
    )
    parser.add_argument("--do-eval", action="store_true")
    parser.add_argument(
        "--samples", type=int, default=3, help="Validation examples to print"
    )
    args = parser.parse_args()

    src = (
        Path(args.ckpt)
        if args.ckpt
        else Path(checkpoint_config.root_dir)
        / checkpoint_config.experiment_name
        / "latest.pt"
    )

    # Snapshot first so training can keep replacing latest.pt.
    snap_dir = Path(checkpoint_config.root_dir) / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap = snap_dir / f"inspect_{src.stem}.pt"
    shutil.copy2(src, snap)
    print("[snapshot created]")

    device = torch.device("cpu")
    ckpt = torch.load(snap, map_location=device, weights_only=False)
    print(
        f"checkpoint step {ckpt['step']}, stage {ckpt['curriculum']['stage']}, best {ckpt['best']}"
    )

    model = build_model().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = T5TokenizerFast.from_pretrained(T5_MODEL)
    dataset = T5InversionDataset(
        embeds_path=data_config.precomputed_embes_path / "train_embeds.npy",
        jsonl_path=data_config.json_pairs_path,
        tokenizer=tokenizer,
        embedding_dim=T5_EMBED_DIM,
        max_length=T5_MAX_LENGTH,
    )
    train_ds, val_ds = make_train_val(
        dataset, val_frac=split_config.val_frac, seed=split_config.seed
    )
    if (
        split_fingerprint(train_ds, val_ds, split_config.seed, split_config.val_frac)
        != ckpt["split"]
    ):
        raise RuntimeError("Validation split differs from the checkpoint's split")

    if args.do_eval:
        acc = evaluate(model, val_ds, args.ratio, device, use_amp=False)
        print(f"masked-token accuracy at ratio {args.ratio:.2f}: {acc:.4f}")

    # Show a few reconstructions: visible tokens kept, masked tokens replaced by predictions.
    gen = torch.Generator().manual_seed(0)
    batch = default_collate([val_ds[i] for i in range(args.samples)])
    labels = batch["labels"]
    masked = sample_mask(labels, args.ratio, generator=gen)
    with torch.no_grad():
        logits = model(batch["emb"], target_ids=labels, masked=masked)
    preds = logits.argmax(dim=-1)
    filled = torch.where(masked, preds, labels)

    for i in range(args.samples):
        keep = batch["attention_mask"][i].bool()
        original = tokenizer.decode(labels[i][keep], skip_special_tokens=True)
        recon = tokenizer.decode(filled[i][keep], skip_special_tokens=True)
        print(f"\n[{i}] original: {original}\n[{i}] recon:    {recon}")


if __name__ == "__main__":
    main()
