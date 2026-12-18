"""Phase 1: progressive masked reconstruction.

Run:     python -m decision_model.train
Resume:  python -m decision_model.train --resume checkpoints/phase1_baseline/latest.pt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import default_collate
from transformers import T5TokenizerFast

from decision_model.checkpoint import (
    CheckpointManager,
    assert_same_split,
    set_global_seed,
)
from decision_model.config import (
    DEVICE,
    T5_EMBED_DIM,
    T5_MAX_LENGTH,
    T5_MODEL,
    checkpoint_config,
    curriculum_config,
    data_config,
    decision_config,
    split_config,
    train_config,
)
from decision_model.curriculum import Curriculum
from decision_model.data import T5InversionDataset, make_train_val, split_fingerprint
from decision_model.masking import mask_labels, sample_mask
from decision_model.model import build_model, token_cross_entropy


@dataclass
class LoopState:
    epoch: int = 0
    batch_in_epoch: int = 0
    global_step: int = 0
    best: tuple[float, float] = (
        -1.0,
        -1.0,
    )  # (ratio, val masked-token accuracy); higher ratio wins, then accuracy # (stage, val masked-token accuracy); higher is better


def autocast(device: torch.device, enabled: bool):
    dtype = torch.bfloat16 if train_config.amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def lr_lambda(warmup: int):
    def f(step: int) -> float:
        return min(1.0, (step + 1) / warmup) if warmup > 0 else 1.0

    return f


def epoch_batches(n: int, epoch: int, batch_size: int, seed: int) -> list[list[int]]:
    """Batch index lists for one epoch. Depends only on (seed, epoch), so resume
    can jump straight to the saved batch without loading the skipped ones."""
    order = np.random.default_rng(seed + epoch).permutation(n).tolist()
    return [order[i : i + batch_size] for i in range(0, n, batch_size)]


@torch.no_grad()
def evaluate(model, val_ds, ratio: float, device: torch.device, use_amp: bool) -> float:
    """Masked-token accuracy on a fixed validation subset with fixed masks."""
    cfg = train_config
    model.eval()
    n = min(cfg.eval_samples, len(val_ds))
    gen = torch.Generator().manual_seed(cfg.eval_seed)

    correct = total = 0
    for start in range(0, n, cfg.batch_size):
        idxs = list(range(start, min(start + cfg.batch_size, n)))
        batch = default_collate([val_ds[i] for i in idxs])
        labels = batch["labels"]
        masked = sample_mask(labels, ratio, generator=gen)  # CPU generator, CPU labels

        with autocast(device, use_amp):
            logits = model(
                batch["emb"].to(device),
                target_ids=labels.to(device),
                masked=masked.to(device),
            )
        preds = logits.argmax(dim=-1).cpu()
        correct += int((preds == labels)[masked].sum())
        total += int(masked.sum())

    model.train()
    return correct / max(total, 1)


def save(mgr, model, optimizer, scheduler, scaler, curriculum, st, split_meta, is_best):
    mgr.save_checkpoint(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": st.epoch,
            "batch_in_epoch": st.batch_in_epoch,
            "best": st.best,
            "curriculum": curriculum.state_dict(),
            "split": split_meta,
            "config": {
                "decision": decision_config.model_dump(mode="json"),
                "train": train_config.model_dump(mode="json"),
                "curriculum": curriculum_config.model_dump(mode="json"),
                "split": split_config.model_dump(mode="json"),
            },
        },
        step=st.global_step,
        is_best=is_best,
    )


def train(resume_path: str | None = None) -> None:
    cfg = train_config
    set_global_seed(cfg.seed)
    device = torch.device(DEVICE)
    use_amp = cfg.amp and device.type == "cuda"

    if decision_config.num_positions != T5_MAX_LENGTH:
        raise ValueError("decision_config.num_positions must equal T5_MAX_LENGTH")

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
    split_meta = split_fingerprint(
        train_ds, val_ds, split_config.seed, split_config.val_frac
    )

    model = build_model().to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(cfg.warmup_steps)
    )
    scaler = torch.amp.GradScaler(
        device.type, enabled=use_amp and cfg.amp_dtype == "fp16"
    )
    curriculum = Curriculum(**curriculum_config.model_dump())
    mgr = CheckpointManager()
    st = LoopState()

    if resume_path:
        ckpt = mgr.load(resume_path, map_location=device)  # restores RNG state
        assert_same_split(ckpt["split"], split_meta)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        curriculum.load_state_dict(ckpt["curriculum"])
        st = LoopState(
            epoch=ckpt["epoch"],
            batch_in_epoch=ckpt["batch_in_epoch"],
            global_step=ckpt["step"],
            best=tuple(ckpt["best"]),
        )
        print(
            f"resumed from {resume_path} at step {st.global_step}, "
            f"ratio {curriculum.ratio:.3f}"
        )

    accum = cfg.grad_accum_steps
    run_loss, run_count = 0.0, 0

    micro_losses: list[float] = []

    while st.global_step < cfg.max_optimizer_steps:
        batches = epoch_batches(len(train_ds), st.epoch, cfg.batch_size, cfg.seed)

        while st.batch_in_epoch < len(batches):
            batch = default_collate([train_ds[i] for i in batches[st.batch_in_epoch]])

            ratios = curriculum.sample_ratios(batch["emb"].size(0))
            masked = sample_mask(batch["labels"], ratios)
            targets = mask_labels(batch["labels"], masked)

            with autocast(device, use_amp):
                logits = model(
                    batch["emb"].to(device),
                    target_ids=batch["labels"].to(device),
                    masked=masked.to(device),
                )
                loss = token_cross_entropy(logits, targets.to(device))

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at step {st.global_step}, batch {st.batch_in_epoch}. Check AMP dtype and inputs."
                )

            scaler.scale(loss / accum).backward()
            l = loss.item()
            run_loss += l
            run_count += 1
            micro_losses.append(l)
            st.batch_in_epoch += 1

            at_boundary = st.batch_in_epoch % accum == 0 or st.batch_in_epoch == len(
                batches
            )
            if not at_boundary:
                continue

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            st.global_step += 1

            step_loss = sum(micro_losses) / len(micro_losses)
            micro_losses.clear()
            event = curriculum.update(step_loss)
            if event is not None:
                print(
                    f"[curriculum] step {st.global_step} | {event} -> "
                    f"ratio {curriculum.ratio:.3f}"
                )

            if st.global_step % cfg.log_every == 0:
                print(
                    f"step {st.global_step} | ratio {curriculum.ratio:.3f} | "
                    f"loss {run_loss / run_count:.4f} | "
                    f"lr {scheduler.get_last_lr()[0]:.2e}"
                )
                run_loss, run_count = 0.0, 0

            is_best = False
            if st.global_step % cfg.eval_every == 0:
                ratio_at_eval = curriculum.ratio
                acc = evaluate(model, val_ds, ratio_at_eval, device, use_amp)
                record = (ratio_at_eval, acc)
                if record > st.best:
                    st.best = record
                    is_best = True
                print(
                    f"[eval] step {st.global_step} | ratio {ratio_at_eval:.3f} | "
                    f"masked acc {acc:.4f} | best {st.best[1]:.4f}"
                )

            if is_best or st.global_step % checkpoint_config.save_every_steps == 0:
                save(
                    mgr,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    curriculum,
                    st,
                    split_meta,
                    is_best,
                )

            if st.global_step >= cfg.max_optimizer_steps:
                break

        if st.batch_in_epoch >= len(batches):
            st.epoch += 1
            st.batch_in_epoch = 0

    save(
        mgr,
        model,
        optimizer,
        scheduler,
        scaler,
        curriculum,
        st,
        split_meta,
        is_best=False,
    )
    print(f"training finished at step {st.global_step}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 1 progressive masked reconstruction"
    )
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()
    train(args.resume)


if __name__ == "__main__":
    main()
