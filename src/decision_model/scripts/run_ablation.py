import torch
from transformers import T5TokenizerFast

from decision_model.ablation import embedding_ablation
from decision_model.checkpoint import CheckpointManager
from decision_model.config import (
    DEVICE,
    T5_EMBED_DIM,
    T5_MAX_LENGTH,
    T5_MODEL,
    data_config,
    split_config,
)
from decision_model.data import T5InversionDataset, make_train_val
from decision_model.model import build_model

device = torch.device(DEVICE)
tokenizer = T5TokenizerFast.from_pretrained(T5_MODEL)
dataset = T5InversionDataset(
    embeds_path=data_config.precomputed_embes_path / "train_embeds.npy",
    jsonl_path=data_config.json_pairs_path,
    tokenizer=tokenizer,
    embedding_dim=T5_EMBED_DIM,
    max_length=T5_MAX_LENGTH,
)
_, val_ds = make_train_val(
    dataset, val_frac=split_config.val_frac, seed=split_config.seed
)

model = build_model().to(device)
ckpt = CheckpointManager().load(
    "decision_model/checkpoints/phase1_baseline/best.pt",
    map_location=device,
    restore_rng=False,
)
model.load_state_dict(ckpt["model"])

for ratio in (0.10, 0.50, 1.0):
    r = embedding_ablation(model, val_ds, ratio, device)
    print(
        f"ratio {ratio:.2f} | true emb acc {r['true']:.4f} | shuffled emb acc {r['shuffled']:.4f}"
    )
