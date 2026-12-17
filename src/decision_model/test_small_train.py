import torch
from torch.utils.data import default_collate
from transformers import T5TokenizerFast

from decision_model.config import (
    DEVICE,
    T5_EMBED_DIM,
    T5_MAX_LENGTH,
    T5_MODEL,
    data_config,
)
from decision_model.data import T5InversionDataset
from decision_model.masking import mask_labels, sample_mask
from decision_model.model import build_model, token_cross_entropy

device = torch.device(DEVICE)
tok = T5TokenizerFast.from_pretrained(T5_MODEL)
ds = T5InversionDataset(
    data_config.precomputed_embes_path / "train_embeds.npy",
    data_config.json_pairs_path,
    tok,
    T5_EMBED_DIM,
    T5_MAX_LENGTH,
)
batch = default_collate([ds[i] for i in range(2)])
masked = sample_mask(batch["labels"], 0.1)
targets = mask_labels(batch["labels"], masked)
model = build_model().to(device).train()

for use_amp in (False, True):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits = model(
            batch["emb"].to(device),
            target_ids=batch["labels"].to(device),
            masked=masked.to(device),
        )
        loss = token_cross_entropy(logits, targets.to(device))
    print("amp", use_amp, "loss", float(loss.detach()))
