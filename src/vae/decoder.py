from collections import Counter

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Special token constants
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD = 0
UNK = 1
BOS = 2
EOS = 3


class CharTokenizer:
    """Character-level tokenizer (kept for backward compatibility)."""

    def __init__(self, chars: list[str], max_len: int = 64) -> None:
        self.itos = SPECIAL_TOKENS + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.max_len = max_len

    @classmethod
    def fit(
        cls, texts: list[str], max_len: int = 64, max_vocab: int = 100
    ) -> "CharTokenizer":
        counts = Counter(c for text in texts for c in text)
        budget = max_vocab - len(SPECIAL_TOKENS)
        chars = [c for c, _ in counts.most_common(budget)]
        return cls(chars, max_len=max_len)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        body = [self.stoi.get(c, UNK) for c in text[: self.max_len - 2]]
        return [BOS] + body + [EOS]

    def batch_encode(self, texts: list[str]) -> Tensor:
        seqs = [self.encode(t) for t in texts]
        out = torch.full((len(seqs), max(len(s) for s in seqs)), PAD, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out

    def decode(self, ids: list[int]) -> str:
        chars = []
        for i in ids:
            if i == EOS:
                break
            if i in (PAD, BOS):
                continue
            chars.append("<unk>" if i == UNK else self.itos[i])
        return "".join(chars)

    def state(self) -> dict:
        return {"chars": self.itos[len(SPECIAL_TOKENS) :], "max_len": self.max_len}

    @classmethod
    def from_state(cls, state: dict) -> "CharTokenizer":
        return cls(state["chars"], max_len=state["max_len"])


class TextDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        vocab_size: int,
        emb_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        word_dropout: float = 0.25,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.word_dropout = word_dropout

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.z_to_h = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.z_to_c = nn.Linear(latent_dim, hidden_dim * num_layers)

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout_layer = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens: Tensor, z: Tensor) -> Tensor:
        B, _L = tokens.shape

        if self.training and self.word_dropout > 0.0:
            mask = torch.rand_like(tokens, dtype=torch.float32) < self.word_dropout
            mask = mask & (tokens > 3)
            tokens = torch.where(mask, torch.ones_like(tokens) * UNK, tokens)

        emb = self.embedding(tokens)

        h0 = self.z_to_h(z).view(self.num_layers, B, self.hidden_dim).contiguous()
        c0 = self.z_to_c(z).view(self.num_layers, B, self.hidden_dim).contiguous()

        out, _ = self.lstm(emb, (h0, c0))
        out = self.dropout_layer(out)
        logits = self.output_proj(out)
        return logits

    def loss(self, z: Tensor, tokens: Tensor) -> tuple[Tensor, int]:
        logits = self(tokens[:, :-1], z)
        targets = tokens[:, 1:]

        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
            ignore_index=PAD,
            reduction="sum",
        )
        n_tokens = (targets != PAD).sum().item()
        return loss, n_tokens

    @torch.no_grad()
    def beam_search(
        self,
        z: Tensor,
        max_len: int,
        beam_size: int = 4,
        repetition_penalty: float = 1.15,
        no_repeat_ngram: int = 3,
        length_penalty: float = 1.0,
    ) -> Tensor:
        """Beam search with repetition penalty and n-gram blocking."""
        self.eval()
        batch_size = z.shape[0]
        device = z.device

        z_beam = z.unsqueeze(1).repeat(1, beam_size, 1).view(batch_size * beam_size, -1)

        tokens = torch.full(
            (batch_size * beam_size, 1), BOS, dtype=torch.long, device=device
        )

        scores = torch.zeros(batch_size * beam_size, device=device)
        scores.view(batch_size, beam_size)[:, 1:] = -1e9

        finished = torch.zeros(batch_size * beam_size, dtype=torch.bool, device=device)

        h0 = (
            self.z_to_h(z_beam)
            .view(self.num_layers, batch_size * beam_size, self.hidden_dim)
            .contiguous()
        )
        c0 = (
            self.z_to_c(z_beam)
            .view(self.num_layers, batch_size * beam_size, self.hidden_dim)
            .contiguous()
        )
        hidden = (h0, c0)

        for step in range(max_len - 1):
            emb = self.embedding(tokens[:, -1:])
            out, hidden = self.lstm(emb, hidden)
            logits = self.output_proj(out[:, -1, :])

            if repetition_penalty != 1.0:
                for i in range(tokens.shape[0]):
                    prev_ids = tokens[i]
                    logits[i, prev_ids] /= repetition_penalty

            if no_repeat_ngram > 0 and step >= no_repeat_ngram - 1:
                for i in range(tokens.shape[0]):
                    ngram = tuple(tokens[i, -(no_repeat_ngram - 1) :].tolist())
                    for j in range(tokens.shape[1] - no_repeat_ngram + 1):
                        prev_ngram = tuple(
                            tokens[i, j : j + no_repeat_ngram - 1].tolist()
                        )
                        if prev_ngram == ngram:
                            next_token = tokens[i, j + no_repeat_ngram - 1].item()
                            logits[i, next_token] = -1e9

            log_probs = F.log_softmax(logits, dim=-1)
            next_scores = scores.unsqueeze(1) + log_probs
            next_scores[finished] = -1e9

            if length_penalty != 1.0:
                next_scores = next_scores / ((step + 1) ** length_penalty)

            next_scores = next_scores.view(batch_size, beam_size * self.vocab_size)
            topk_scores, topk_indices = next_scores.topk(beam_size, dim=-1)

            beam_indices = topk_indices // self.vocab_size
            token_indices = topk_indices % self.vocab_size

            prev_tokens = tokens.view(batch_size, beam_size, -1)
            prev_tokens = prev_tokens.gather(
                1, beam_indices.unsqueeze(-1).expand(-1, -1, prev_tokens.shape[-1])
            )

            h = hidden[0].view(self.num_layers, batch_size, beam_size, self.hidden_dim)
            c = hidden[1].view(self.num_layers, batch_size, beam_size, self.hidden_dim)

            h = h.gather(
                2,
                beam_indices.view(1, batch_size, beam_size, 1).expand(
                    self.num_layers, -1, -1, self.hidden_dim
                ),
            )
            c = c.gather(
                2,
                beam_indices.view(1, batch_size, beam_size, 1).expand(
                    self.num_layers, -1, -1, self.hidden_dim
                ),
            )

            hidden = (
                h.view(self.num_layers, batch_size * beam_size, self.hidden_dim),
                c.view(self.num_layers, batch_size * beam_size, self.hidden_dim),
            )

            tokens = torch.cat(
                [
                    prev_tokens.reshape(batch_size * beam_size, -1),
                    token_indices.view(-1, 1),
                ],
                dim=-1,
            )
            scores = topk_scores.view(-1)

            finished = (token_indices.view(-1) == EOS) | finished.view(
                batch_size, beam_size
            ).gather(1, beam_indices).view(-1)

            if finished.all():
                break

        scores = scores.view(batch_size, beam_size)
        best_beams = scores.argmax(dim=-1)

        tokens = tokens.view(batch_size, beam_size, -1)
        best_tokens = tokens.gather(
            1, best_beams.view(-1, 1, 1).expand(-1, -1, tokens.shape[-1])
        ).squeeze(1)

        return best_tokens
