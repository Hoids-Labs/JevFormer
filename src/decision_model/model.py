"""Parallel decision model: GTR-T5 encoder stack with bidirectional decision tokens.

Input:  precomputed sentence embedding [B, 768]
Output: vocabulary logits for every decision position [B, num_positions, vocab_size],
        produced in a single forward pass.

The decision positions run through the T5 encoder stack, which is bidirectional.
The pretrained decoder is not used, so there is no causal mask to work around.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import T5EncoderModel

from decision_model.config import (
    DEVICE,
    T5_EMBED_DIM,
    DecisionModelConfig,
    decision_config,
)
from decision_model.data import IGNORE_INDEX


class EmbeddingConditioner(nn.Module):
    """Maps a sentence embedding to `num_prefix` tokens in the encoder's width."""

    def __init__(self, in_dim: int, d_model: int, num_prefix: int):
        super().__init__()
        self.num_prefix = num_prefix
        self.d_model = d_model
        self.proj = nn.Linear(in_dim, num_prefix * d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:  # [B, in_dim] -> [B, P, d]
        x = self.proj(emb).view(emb.size(0), self.num_prefix, self.d_model)
        return self.norm(x)


class DecisionTokens(nn.Module):
    """Learnable per-position tokens plus absolute position embeddings and an optional latent."""

    def __init__(self, num_positions: int, d_model: int, latent_dim: int):
        super().__init__()
        self.num_positions = num_positions
        self.latent_dim = latent_dim
        self.tokens = nn.Parameter(torch.randn(num_positions, d_model) * 0.02)
        self.positions = nn.Embedding(num_positions, d_model)
        nn.init.normal_(self.positions.weight, std=0.02)
        self.latent_proj = nn.Linear(latent_dim, d_model) if latent_dim > 0 else None

    def forward(
        self, batch_size: int, latent: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = (
            (self.tokens + self.positions.weight)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )
        if self.latent_proj is not None:
            if latent is None:
                latent = torch.zeros(
                    batch_size, self.latent_dim, device=self.tokens.device
                )
            # One latent per sample, added identically to every decision position.
            x = x + self.latent_proj(latent).unsqueeze(1)
        return x


class ParallelDecisionModel(nn.Module):
    def __init__(
        self,
        encoder: T5EncoderModel,
        *,
        num_positions: int,
        num_prefix: int = 1,
        latent_dim: int = 0,
        in_dim: int = T5_EMBED_DIM,
    ):
        super().__init__()
        d_model = encoder.config.d_model
        self.encoder = encoder
        self.conditioner = EmbeddingConditioner(in_dim, d_model, num_prefix)
        self.decisions = DecisionTokens(num_positions, d_model, latent_dim)
        # Untied output head, initialized from the pretrained input embedding matrix.
        self.vocab_head = nn.Linear(d_model, encoder.config.vocab_size, bias=False)
        with torch.no_grad():
            self.vocab_head.weight.copy_(encoder.get_input_embeddings().weight)

        enc_dtype = next(encoder.parameters()).dtype
        self.conditioner.to(enc_dtype)
        self.decisions.to(enc_dtype)
        self.vocab_head.to(enc_dtype)

        self.register_buffer(
            "logit_scale", torch.tensor(d_model**-0.5), persistent=False
        )

        self.mask_embedding = nn.Parameter(torch.randn(d_model) * 0.02)

        self.slot_proj = nn.Linear(in_dim, d_model)
        nn.init.zeros_(self.slot_proj.weight)
        nn.init.zeros_(self.slot_proj.bias)

    def forward(
        self,
        emb: torch.Tensor,
        latent: torch.Tensor | None = None,
        target_ids: torch.Tensor
        | None = None,  # [B, L] ground truth, IGNORE_INDEX on padding
        masked: torch.Tensor | None = None,  # [B, L] bool, True = hide this position
    ) -> torch.Tensor:
        B = emb.size(0)
        if latent is None and self.training and self.decisions.latent_dim > 0:
            latent = torch.randn(B, self.decisions.latent_dim, device=emb.device)

        prefix = self.conditioner(emb)  # [B, P, d]
        decisions = self.decisions(B, latent=latent)  # [B, L, d]
        attn = torch.ones(
            B, prefix.size(1) + decisions.size(1), dtype=torch.long, device=emb.device
        )
        cond = self.slot_proj(emb).unsqueeze(
            1
        )  # [B, 1, d], broadcast to every decision slot
        decisions = decisions + cond

        if target_ids is not None:
            if masked is None:
                raise ValueError("masked must be provided together with target_ids")
            valid = target_ids != IGNORE_INDEX
            ids = target_ids.clamp(min=0)
            visible = self.encoder.get_input_embeddings()(
                ids
            ) + self.decisions.positions.weight.unsqueeze(0)
            hidden_slots = (
                decisions + self.mask_embedding
            )  # learned token for hidden positions
            decisions = torch.where(masked.unsqueeze(-1), hidden_slots, visible)
            attn[:, prefix.size(1) :] = (
                valid.long()
            )  # padded decision slots are ignored
            visible = visible + cond

        x = torch.cat([prefix, decisions], dim=1)
        hidden = self.encoder(inputs_embeds=x, attention_mask=attn).last_hidden_state
        hidden = hidden[:, prefix.size(1) :] * self.logit_scale.to(hidden.dtype)
        return self.vocab_head(hidden)


def token_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over decision positions. Padded positions (IGNORE_INDEX) are excluded."""
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            f"logits positions {tuple(logits.shape[:2])} do not match labels {tuple(labels.shape)}"
        )
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def build_model(cfg: DecisionModelConfig = decision_config) -> ParallelDecisionModel:
    # The GTR checkpoint ships in fp16. Training in fp16 without AMP is unstable,
    # so load everything in fp32. Mixed precision is added in the training loop.
    encoder = T5EncoderModel.from_pretrained(cfg.encoder_init).float()
    if cfg.freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad_(False)
    return ParallelDecisionModel(
        encoder,
        num_positions=cfg.num_positions,
        num_prefix=cfg.num_prefix,
        latent_dim=cfg.latent_dim,
    )


def main():
    """Smoke test with real GTR-T5 weights. Use this to check memory before training."""
    from torchinfo import summary

    device = torch.device(DEVICE)
    model = build_model().to(device).train()

    summary(model)

    B = 2  # start small for testing
    emb = torch.randn(B, T5_EMBED_DIM, device=device)
    labels = torch.randint(
        0,
        model.encoder.config.vocab_size,
        (B, decision_config.num_positions),
        device=device,
    )

    logits = model(emb)
    loss = token_cross_entropy(logits, labels)
    loss.backward()

    print("logits:", tuple(logits.shape))
    print("loss:", float(loss.detach()))
    if device.type == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
