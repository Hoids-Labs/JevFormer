import torch
from torch.utils.data import default_collate

from decision_model.masking import sample_mask


@torch.no_grad()
def embedding_ablation(model, val_ds, ratio, device, n=256, bs=2):
    model.eval()
    n = min(n, len(val_ds))
    items = [val_ds[i] for i in range(n)]
    results = {}
    for mode in ("true", "shuffled"):
        gen = torch.Generator().manual_seed(1234)  # same masks for both modes
        correct = total = 0
        for s in range(0, n, bs):
            batch = default_collate(items[s : s + bs])
            labels = batch["labels"]
            masked = sample_mask(labels, ratio, generator=gen)
            emb = batch["emb"]
            if mode == "shuffled":
                emb = torch.roll(
                    emb, shifts=1, dims=0
                )  # each sample gets a neighbour's embedding
            logits = model(
                emb.to(device), target_ids=labels.to(device), masked=masked.to(device)
            )
            preds = logits.argmax(dim=-1).cpu()
            correct += int((preds == labels)[masked].sum())
            total += int(masked.sum())
        results[mode] = correct / max(total, 1)
    model.train()
    return results
