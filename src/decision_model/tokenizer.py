from __future__ import annotations

import torch
from transformers import T5EncoderModel, T5TokenizerFast

from decision_model.config import DEVICE, T5_MAX_LENGTH, T5_MODEL, T5_POOLING


class T5Embedder:
    def __init__(self, model_name: str = T5_MODEL, device: str = DEVICE):
        self.device = device
        self.tokenizer = T5TokenizerFast.from_pretrained(model_name)
        self.model = T5EncoderModel.from_pretrained(model_name).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=T5_MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**enc).last_hidden_state  # (B, L, 768)

            if T5_POOLING == "mean":
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            elif T5_POOLING == "last":
                lengths = enc["attention_mask"].sum(1) - 1
                pooled = hidden[
                    torch.arange(hidden.size(0), device=hidden.device), lengths
                ]
            else:
                raise ValueError(f"Unknown pooling: {T5_POOLING}")

            out.append(pooled.cpu())
        return torch.cat(out, 0)  # (N, 768) on CPU


if __name__ == "__main__":
    tokenizer = T5Embedder()
    embeds = tokenizer.encode(["Capital of france is", "56 + 98 is"])
    print(embeds)
