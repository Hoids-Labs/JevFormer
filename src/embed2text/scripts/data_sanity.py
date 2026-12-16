import torch

from embed2text.config import DEVICE, T5_MODEL
from embed2text.data import make_train_val
from embed2text.tokenizer import T5Embedder

embedder = T5Embedder(T5_MODEL, DEVICE)
tr_e, tr_t, va_e, va_t = make_train_val()

# alignment check: re-encode 20 val texts and compare
sample = va_t[:20]
re = torch.tensor(embedder.encode(sample), dtype=torch.float32)
cos = torch.nn.functional.cosine_similarity(re, va_e[:20], dim=-1)
print("cos sim (recomputed vs stored):", cos.min().item(), cos.mean().item())
# expect > 0.99. If not, your jsonl is misaligned or mxbai changed.
