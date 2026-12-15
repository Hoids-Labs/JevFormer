"""Word-level tokenizer built from local training text. No model downloads."""

import re
from collections import Counter

import torch
from torch import Tensor

from vae.decoder import BOS, EOS, PAD, SPECIAL_TOKENS, UNK

# Words (with inner apostrophes kept, so "France's" and "don't" stay whole)
# or single punctuation marks.
_TOKEN_RE = re.compile(r"\w+(?:'\w+)*|[^\w\s]")
_NO_SPACE_BEFORE = frozenset([",", ".", ";", ":", "!", "?", ")", "]", "}", "%"])
_NO_SPACE_AFTER = frozenset(["(", "[", "{", "$", "#"])


class WordTokenizer:
    """Same interface as CharTokenizer, so the decoder code does not change."""

    def __init__(self, words: list[str], max_len: int = 64) -> None:
        self.itos = SPECIAL_TOKENS + list(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.max_len = max_len

    @classmethod
    def fit(
        cls,
        texts: list[str],
        max_len: int = 64,
        max_vocab: int = 8000,
        min_count: int = 2,
    ) -> "WordTokenizer":
        counts = Counter(t for text in texts for t in _TOKEN_RE.findall(text))
        budget = max_vocab - len(SPECIAL_TOKENS)
        words = [w for w, c in counts.most_common(budget) if c >= min_count]
        return cls(words, max_len=max_len)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        body = [
            self.stoi.get(w, UNK) for w in _TOKEN_RE.findall(text)[: self.max_len - 2]
        ]
        return [BOS] + body + [EOS]

    def batch_encode(self, texts: list[str]) -> Tensor:
        seqs = [self.encode(t) for t in texts]
        out = torch.full((len(seqs), max(len(s) for s in seqs)), PAD, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out

    def decode(self, ids: list[int]) -> str:
        words = []
        for i in ids:
            if i == EOS:
                break
            if i in (PAD, BOS):
                continue
            words.append("<unk>" if i == UNK else self.itos[i])

        out, prev = "", ""
        for w in words:
            if out and w not in _NO_SPACE_BEFORE and prev not in _NO_SPACE_AFTER:
                out += " "
            out += w
            prev = w
        return out

    def unk_rate(self, text: str) -> float:
        ids = self.encode(text)[1:-1]
        return sum(i == UNK for i in ids) / max(len(ids), 1)

    def state(self) -> dict:
        return {"words": self.itos[len(SPECIAL_TOKENS) :], "max_len": self.max_len}

    @classmethod
    def from_state(cls, state: dict) -> "WordTokenizer":
        return cls(state["words"], max_len=state["max_len"])
