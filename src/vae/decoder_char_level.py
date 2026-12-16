"""Autoregressive text decoder conditioned on a VAE latent code z."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


class CharTokenizer:
    """Character-level tokenizer. Replace with a subword tokenizer if you have one."""

    def __init__(self, chars: list[str], max_len: int = 128) -> None:
        self.itos = SPECIAL_TOKENS + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.max_len = max_len

    @classmethod
    def fit(cls, texts: list[str], max_len: int = 128) -> "CharTokenizer":
        chars = sorted({c for t in texts for c in t})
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
            chars.append("?" if i == UNK else self.itos[i])
        return "".join(chars)


class TextDecoder(nn.Module):
    """GRU decoder. The latent z sets the initial hidden state and is added to every input step."""

    def __init__(
        self,
        latent_dim: int,
        vocab_size: int,
        emb_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        word_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.word_dropout = word_dropout

        self.tok_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.z_to_input = nn.Linear(latent_dim, emb_dim)
        self.z_to_hidden = nn.Linear(latent_dim, num_layers * hidden_dim)
        self.gru = nn.GRU(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def _init_state(self, z: Tensor) -> Tensor:
        h = torch.tanh(self.z_to_hidden(z))  # (B, L*H)
        return (
            h.view(z.shape[0], self.num_layers, self.hidden_dim)
            .transpose(0, 1)
            .contiguous()
        )

    def forward(self, z: Tensor, inputs: Tensor) -> Tensor:
        """inputs: (B, T) decoder input tokens, starting with BOS. Returns logits (B, T, V)."""
        if self.training and self.word_dropout > 0:
            # Replace some input tokens with UNK so the decoder learns to use z, not only the prefix.
            drop = torch.rand(inputs.shape, device=inputs.device) < self.word_dropout
            drop = drop & (inputs != BOS) & (inputs != PAD)
            inputs = inputs.masked_fill(drop, UNK)

        emb = self.tok_emb(inputs) + self.z_to_input(z).unsqueeze(1)
        out, _ = self.gru(self.drop(emb), self._init_state(z))
        return self.out(self.drop(out))

    def loss(self, z: Tensor, tokens: Tensor) -> tuple[Tensor, int]:
        """
        tokens: (B, T) = [BOS, x1 ... xn, EOS, PAD ...].
        Returns (summed cross-entropy, number of scored tokens) so callers can
        normalize per token or per sample.
        """
        logits = self(z, tokens[:, :-1])
        targets = tokens[:, 1:]
        loss_sum = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
            ignore_index=PAD,
            reduction="sum",
        )
        n_tokens = int((targets != PAD).sum().item())
        return loss_sum, n_tokens

    @torch.no_grad()
    def generate(self, z: Tensor, max_len: int = 128) -> Tensor:
        """Greedy decoding. Call model.eval() first. Returns (B, <=max_len) token ids."""
        B = z.shape[0]
        tok = torch.full((B, 1), BOS, dtype=torch.long, device=z.device)
        h = self._init_state(z)
        z_in = self.z_to_input(z).unsqueeze(1)
        done = torch.zeros(B, dtype=torch.bool, device=z.device)
        outputs = []

        for _ in range(max_len):
            emb = self.tok_emb(tok) + z_in
            out, h = self.gru(emb, h)
            tok = self.out(out[:, -1]).argmax(dim=-1, keepdim=True)
            outputs.append(tok)
            done = done | (tok.squeeze(1) == EOS)
            if bool(done.all()):
                break

        return torch.cat(outputs, dim=1)
