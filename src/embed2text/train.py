import os

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, T5TokenizerFast

from embed2text.config import (
    DEVICE,
    T5_BATCH_SIZE,
    T5_EMBED_DIM,
    T5_MODEL,
    TRAIN_EPOCHS,
)
from embed2text.data import T5InversionDataset, make_train_val

torch.cuda.empty_cache()

# --- sanity-check limits: set to None for full 90k ---
MAX_TRAIN_SAMPLES = 1000
MAX_VAL_SAMPLES = 200

CKPT_DIR = "checkpoints/t5_inverter"
# Set to a checkpoint path to resume, e.g. "checkpoints/t5_inverter/epoch_5.pt"
RESUME_FROM = "checkpoints/t5_inverter/epoch_1.pt"


class T5Inverter(nn.Module):
    def __init__(self, model_name=T5_MODEL, embed_dim=T5_EMBED_DIM, num_pseudo=16):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(model_name)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_pseudo * embed_dim),
        )
        self.num_pseudo = num_pseudo
        self.embed_dim = embed_dim

    def forward(self, emb, labels=None, attention_mask=None):
        pseudo = self.projector(emb).view(emb.size(0), self.num_pseudo, self.embed_dim)
        enc_out = self.t5.encoder(inputs_embeds=pseudo)
        return self.t5(
            encoder_outputs=enc_out,
            labels=labels,
            attention_mask=attention_mask,
        )

    @torch.no_grad()
    def generate_from_emb(self, emb, max_new_tokens=64):
        pseudo = self.projector(emb).view(emb.size(0), self.num_pseudo, self.embed_dim)
        enc_out = self.t5.encoder(inputs_embeds=pseudo)
        return self.t5.generate(
            encoder_outputs=enc_out,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )


def evaluate(model, loader, device, desc="[val]"):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    val_pbar = tqdm(loader, desc=desc, unit="batch", leave=False)
    with torch.no_grad():
        for batch in val_pbar:
            emb = batch["emb"].to(device)
            labels = batch["labels"].to(device)
            mask = batch["attention_mask"].to(device)
            loss = model(emb, labels=labels, attention_mask=mask).loss
            total_loss += loss.item()
            n_batches += 1
            val_pbar.set_postfix({"val_loss": f"{total_loss / n_batches:.4f}"})
    return total_loss / max(1, n_batches)


def save_checkpoint(model, optimizer, epoch, val_loss, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": {
                "t5_model": T5_MODEL,
                "embed_dim": T5_EMBED_DIM,
                "num_pseudo": model.num_pseudo,
            },
        },
        path,
    )


def load_checkpoint(model, optimizer, path):
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(DEVICE)
    print(
        f"[resume] loaded {path} | epoch={ckpt.get('epoch')} | "
        f"val_loss={ckpt.get('val_loss')}"
    )
    return ckpt.get("epoch", 0)


def train():
    tokenizer = T5TokenizerFast.from_pretrained(T5_MODEL)

    tr_emb, tr_txt, va_emb, va_txt = make_train_val()
    if MAX_TRAIN_SAMPLES is not None:
        tr_emb, tr_txt = tr_emb[:MAX_TRAIN_SAMPLES], tr_txt[:MAX_TRAIN_SAMPLES]
    if MAX_VAL_SAMPLES is not None:
        va_emb, va_txt = va_emb[:MAX_VAL_SAMPLES], va_txt[:MAX_VAL_SAMPLES]
    print(f"Using {len(tr_txt)} train, {len(va_txt)} val")

    tr_ds = T5InversionDataset(tr_emb, tr_txt, tokenizer)
    va_ds = T5InversionDataset(va_emb, va_txt, tokenizer)

    tr_loader = DataLoader(
        tr_ds, batch_size=T5_BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    va_loader = DataLoader(
        va_ds, batch_size=T5_BATCH_SIZE, shuffle=False, num_workers=2
    )

    model = T5Inverter(T5_MODEL).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    start_epoch = 0
    best_val = float("inf")
    if RESUME_FROM:
        start_epoch = load_checkpoint(model, optimizer, RESUME_FROM)
        best_val = torch.load(RESUME_FROM, map_location="cpu").get(
            "val_loss", float("inf")
        )

    os.makedirs(CKPT_DIR, exist_ok=True)

    for epoch in range(start_epoch, TRAIN_EPOCHS):
        model.train()
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(
            tr_loader,
            desc=f"Epoch {epoch + 1}/{TRAIN_EPOCHS} [train]",
            unit="batch",
        )
        for batch in pbar:
            emb = batch["emb"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)

            optimizer.zero_grad()
            loss = model(emb, labels=labels, attention_mask=mask).loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
            avg_loss = running_loss / n_batches
            lr = optimizer.param_groups[0]["lr"]

            # Live postfix: avg loss + current lr + batch loss
            pbar.set_postfix(
                {
                    "loss": f"{avg_loss:.4f}",
                    "batch_loss": f"{loss.item():.4f}",
                    "lr": f"{lr:.2e}",
                }
            )

        train_loss = running_loss / max(1, n_batches)

        val_loss = evaluate(
            model,
            va_loader,
            DEVICE,
            desc=f"Epoch {epoch + 1}/{TRAIN_EPOCHS} [val]  ",
        )
        print(
            f"Epoch {epoch + 1}/{TRAIN_EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )

        epoch_path = f"{CKPT_DIR}/epoch_{epoch + 1}.pt"
        save_checkpoint(model, optimizer, epoch + 1, val_loss, epoch_path)
        print(f"[save] {epoch_path}")

        if val_loss < best_val:
            best_val = val_loss
            best_path = f"{CKPT_DIR}/best.pt"
            save_checkpoint(model, optimizer, epoch + 1, val_loss, best_path)
            print(f"[save] {best_path} (new best val_loss={best_val:.4f})")

        # Generation sanity check
        model.eval()
        n_show = min(3, len(va_txt))
        with torch.no_grad():
            emb = va_emb[:n_show].to(DEVICE)
            gen_ids = model.generate_from_emb(emb, max_new_tokens=64)
            gen_texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        print("--- sample reconstructions ---")
        for i in range(n_show):
            print(f"  GT : {va_txt[i][:120]}")
            print(f"  GEN: {gen_texts[i][:120]}")
        print("------------------------------")


if __name__ == "__main__":
    train()
