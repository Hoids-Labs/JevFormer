"""
Train a text decoder on top of a frozen VAE encoder, then evaluate reconstruction.
Usage:
python -m vae.scripts.run_decoder            # train, then evaluate
python -m vae.scripts.run_decoder --eval     # evaluate the saved decoder only
"""

import argparse
import difflib
import random
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch import nn
from torch.optim import Adam
from tqdm.auto import tqdm

from vae.config import (
    data_config,
    decoder_checkpoint_dir,
    device,
    encoder_checkpoint_dir,
)
from vae.decoder import SPECIAL_TOKENS, TextDecoder
from vae.model import VAE
from vae.tokenizer import get_embeddings
from vae.word_tokenizer import WordTokenizer

DEVICE = device
RUN_NUM = 6
DECODER_RUN = 7  # Step 3: new run number
PRECOMPUTED_DIR = Path("data/precomputed_embeds")


@dataclass
class DecoderConfig:
    encoder_run: int = RUN_NUM
    out_dir: str = str(decoder_checkpoint_dir / f"run_{DECODER_RUN}")
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0
    emb_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 2
    dropout: float = 0.1
    word_dropout: float = 0.2  # Step 2: reduced from 0.5
    max_len: int = 64
    max_vocab: int = 30000  # Step 2: increased from 8000
    min_count: int = 1  # Step 2: reduced from 2
    max_train_samples: int = 10000
    max_val_samples: int = 500
    seed: int = 42
    # generation
    beam_size: int = 4
    repetition_penalty: float = 1.15
    no_repeat_ngram: int = 3
    length_penalty: float = 1.0


def gen_kwargs(cfg: DecoderConfig) -> dict:
    return {
        "max_len": cfg.max_len,
        "beam_size": cfg.beam_size,
        "repetition_penalty": cfg.repetition_penalty,
        "no_repeat_ngram": cfg.no_repeat_ngram,
        "length_penalty": cfg.length_penalty,
    }


_WORD_RE = re.compile(r"\w+")


def _reference(tok, text: str) -> str:
    """The text as the tokenizer can represent it. Exact match is judged against this."""
    return tok.decode(tok.encode(text))


def content_word_recall(pred: str, ref: str) -> float:
    """Fraction of longer reference words (length > 3) that the prediction contains."""
    ref_words = {w.lower() for w in _WORD_RE.findall(ref) if len(w) > 3}
    if not ref_words:
        return 0.0
    pred_words = {w.lower() for w in _WORD_RE.findall(pred)}
    return len(ref_words & pred_words) / len(ref_words)


# ---------------------------------------------------------------------------
# Data: texts from the raw dataset, embeddings from the precomputed files
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _raw_dataset():
    return load_dataset(str(data_config.DATA_PATH))


def _text_column(ds) -> str:
    if "text" in ds.column_names:
        return "text"
    if "texts" in ds.column_names:
        return "texts"
    raise KeyError(f"No 'text' or 'texts' column. Available: {ds.column_names}")


def _split_name(names, candidates) -> str | None:
    return next((c for c in candidates if c in names), None)


def load_texts(split: str, max_samples: int | None) -> list[str]:
    """Raw texts for a split, in dataset row order, truncated to max_samples."""
    ds = _raw_dataset()[split]
    col = _text_column(ds)
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    return list(ds.select(range(n))[col])


def check_alignment(embeds: torch.Tensor, texts: list[str]) -> None:
    """Recompute embeddings for a few texts and compare with the precomputed rows."""
    idx = sorted({0, len(texts) // 2, len(texts) - 1})
    fresh = torch.as_tensor(
        get_embeddings([texts[i] for i in idx]), dtype=torch.float32
    )
    stored = embeds[idx].float().cpu()
    cos = F.cosine_similarity(fresh, stored, dim=-1)
    if not bool((cos > 0.99).all()):
        raise ValueError(
            "Precomputed embeddings do not match the raw texts row by row "
            f"(cosine similarities: {cos.tolist()}). The decoder would train on "
            "mismatched pairs. Regenerate the precomputed files from the same "
            "rows, in the same order, or store the texts alongside them."
        )
    print(f"[decoder] alignment check passed (cosine {cos.min().item():.4f} min)")


def load_split(split: str, max_samples: int | None) -> tuple[torch.Tensor, list[str]]:
    """Return (embeddings, texts) for one split, aligned by row."""
    texts = load_texts(split, max_samples)
    embed_file = PRECOMPUTED_DIR / f"{split}_embeds.pt"
    if embed_file.is_file():
        embeds = torch.load(embed_file, weights_only=True)[: len(texts)]
        if len(embeds) != len(texts):
            raise ValueError(
                f"Split '{split}': {len(embeds)} precomputed rows vs {len(texts)} texts"
            )
        check_alignment(embeds, texts)
    else:
        print(f"[decoder] no precomputed embeddings for '{split}', computing them now")
        embeds = torch.as_tensor(get_embeddings(texts), dtype=torch.float32)
    return embeds.float(), texts


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def load_encoder(run: int) -> VAE:
    path = encoder_checkpoint_dir / f"run_{run}" / "latest.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Encoder checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model = VAE(**ckpt["model_config"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def encode_embeddings(
    encoder: VAE, embeds: torch.Tensor, batch_size: int = 512
) -> torch.Tensor:
    """Latent means for a tensor of raw embeddings. Uses mu, not a sample."""
    out = []
    for i in range(0, len(embeds), batch_size):
        x = embeds[i : i + batch_size].to(DEVICE)
        mu, _ = encoder.encode(encoder.normalize(x))
        out.append(mu.cpu())
    return torch.cat(out)


@torch.no_grad()
def val_cross_entropy(decoder, z, texts, tok, batch_size=256) -> float:
    decoder.eval()
    total, count = 0.0, 0
    for i in range(0, len(texts), batch_size):
        zb = z[i : i + batch_size].to(DEVICE)
        tokens = tok.batch_encode(texts[i : i + batch_size]).to(DEVICE)
        loss_sum, n = decoder.loss(zb, tokens)
        total += loss_sum.item()
        count += n
    return total / max(count, 1)


@torch.no_grad()
def evaluate_reconstruction(decoder, tok, z, texts, gen: dict, batch_size=256) -> dict:
    decoder.eval()
    exact, sim_sum, recall_sum, unk_sum = 0, 0.0, 0.0, 0.0
    examples = []
    for i in range(0, len(texts), batch_size):
        zb = z[i : i + batch_size].to(DEVICE)
        out = decoder.beam_search(zb, **gen).cpu().tolist()
        for pred_ids, text in zip(out, texts[i : i + batch_size]):
            ref = _reference(tok, text)
            pred = tok.decode(pred_ids)
            exact += int(pred == ref)
            sim_sum += difflib.SequenceMatcher(None, pred, ref).ratio()
            recall_sum += content_word_recall(pred, ref)
            unk_sum += tok.unk_rate(text)
            if len(examples) < 5:
                examples.append((ref, pred))
    n = max(len(texts), 1)
    return {
        "exact_match": exact / n,
        "text_similarity": sim_sum / n,
        "content_word_recall": recall_sum / n,
        "unk_rate": unk_sum / n,
        "examples": examples,
    }


@torch.no_grad()
def reconstruct(encoder, decoder, tok, prompts: list[str], gen: dict) -> list[str]:
    decoder.eval()
    x = torch.as_tensor(get_embeddings(prompts), device=DEVICE, dtype=torch.float32)
    mu, _ = encoder.encode(encoder.normalize(x))
    out = decoder.beam_search(mu, **gen).cpu().tolist()
    return [tok.decode(g) for g in out]


def save_checkpoint(
    path: Path, decoder, tok, cfg: DecoderConfig, history: list[dict]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "decoder_state_dict": decoder.state_dict(),
            "decoder_kwargs": {
                "latent_dim": decoder.latent_dim,
                "vocab_size": decoder.vocab_size,
                "emb_dim": cfg.emb_dim,
                "hidden_dim": cfg.hidden_dim,
                "num_layers": cfg.num_layers,
                "dropout": cfg.dropout,
                "word_dropout": cfg.word_dropout,
            },
            "tokenizer": tok.state(),
            "max_len": tok.max_len,
            "encoder_run": cfg.encoder_run,
            "config": asdict(cfg),
            "history": history,
        },
        path,
    )


def load_decoder(path: Path) -> tuple[TextDecoder, WordTokenizer]:
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    tok = WordTokenizer.from_state(ckpt["tokenizer"])
    decoder = TextDecoder(**ckpt["decoder_kwargs"]).to(DEVICE)
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    decoder.eval()
    return decoder, tok


def val_split_name() -> str | None:
    return _split_name(_raw_dataset().keys(), ("validation", "val", "test"))


# ---------------------------------------------------------------------------
# Step 1: BOW Probe to test if z contains content words
# ---------------------------------------------------------------------------


def bow_matrix(tok, texts, device):
    Y = torch.zeros(len(texts), tok.vocab_size, device=device)
    for i, t in enumerate(texts):
        ids = torch.tensor(tok.encode(t)[1:-1], device=device, dtype=torch.long)
        if ids.numel():
            Y[i, ids] = 1.0
    Y[:, : len(SPECIAL_TOKENS)] = 0.0
    return Y


def probe_bow(z_tr, txt_tr, z_va, txt_va, tok, epochs=30, batch=512, lr=1e-3, k=10):
    """Linear probe: can z predict which content words appear in the text?"""
    head = nn.Linear(z_tr.shape[1], tok.vocab_size).to(DEVICE)
    opt = Adam(head.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(txt_tr)).tolist()
        for i in range(0, len(perm), batch):
            idx = perm[i : i + batch]
            y = bow_matrix(tok, [txt_tr[j] for j in idx], DEVICE)
            z = z_tr[idx].to(DEVICE)
            loss = F.binary_cross_entropy_with_logits(
                head(z), y, reduction="sum"
            ) / len(idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    content = torch.tensor([len(w) > 3 for w in tok.itos], device=DEVICE)
    Yv = bow_matrix(tok, txt_va, DEVICE)
    gold = Yv.bool() & content

    # Unconditional baseline: rank content words by document frequency in training text
    df = torch.zeros(tok.vocab_size, device=DEVICE)
    for i in range(0, len(txt_tr), batch):
        df += bow_matrix(tok, txt_tr[i : i + batch], DEVICE).sum(0)
    prior = df.unsqueeze(0).expand_as(Yv)

    def recall(scores):
        scores = scores.masked_fill(~content, -1e9)
        top = scores.topk(k, dim=1).indices
        hit = gold.gather(1, top).sum(1).float()
        n = gold.sum(1).float()
        keep = n > 0
        return (hit[keep] / n[keep]).mean().item()

    with torch.no_grad():
        probe = head(z_va.to(DEVICE))
    return {"probe_recall": recall(probe), "prior_recall": recall(prior)}


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def train(cfg: DecoderConfig):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    encoder = load_encoder(cfg.encoder_run)
    emb_tr, txt_tr = load_split("train", cfg.max_train_samples)
    z_tr = encode_embeddings(encoder, emb_tr)
    vs = val_split_name()
    if vs is not None:
        emb_va, txt_va = load_split(vs, cfg.max_val_samples)
        z_va = encode_embeddings(encoder, emb_va)
    else:
        z_va, txt_va = None, []
    tok = WordTokenizer.fit(
        txt_tr, max_len=cfg.max_len, max_vocab=cfg.max_vocab, min_count=cfg.min_count
    )
    print(
        f"[decoder] train texts: {len(txt_tr)} | vocab size: {tok.vocab_size} "
        f"| latent dim: {z_tr.shape[1]}"
    )
    decoder = TextDecoder(
        latent_dim=z_tr.shape[1],
        vocab_size=tok.vocab_size,
        emb_dim=cfg.emb_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        word_dropout=cfg.word_dropout,
    ).to(DEVICE)
    opt = Adam(decoder.parameters(), lr=cfg.lr)
    ckpt_path = Path(cfg.out_dir) / "decoder.pt"
    history: list[dict] = []
    for epoch in range(1, cfg.epochs + 1):
        decoder.train()
        perm = torch.randperm(len(txt_tr)).tolist()
        total, count = 0.0, 0
        for i in tqdm(
            range(0, len(perm), cfg.batch_size),
            desc=f"Decoder[{epoch}/{cfg.epochs}]",
            unit="batch",
        ):
            idx = perm[i : i + cfg.batch_size]
            z = z_tr[idx].to(DEVICE)
            tokens = tok.batch_encode([txt_tr[j] for j in idx]).to(DEVICE)
            loss_sum, n = decoder.loss(z, tokens)
            opt.zero_grad(set_to_none=True)
            (loss_sum / max(n, 1)).backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), cfg.grad_clip)
            opt.step()
            total += loss_sum.item()
            count += n
        metrics = {"epoch": float(epoch), "train_ce_per_token": total / max(count, 1)}
        if z_va is not None:
            metrics["val_ce_per_token"] = val_cross_entropy(decoder, z_va, txt_va, tok)
        history.append(metrics)
        print(f"[decoder] epoch {epoch}: {metrics}")
        save_checkpoint(ckpt_path, decoder, tok, cfg, history)
    return decoder, tok, history


@torch.no_grad()
def latent_usage(decoder, z, texts, tok, batch_size=256):
    decoder.eval()
    z_shuffled = z[torch.randperm(len(z))]
    z_zero = torch.zeros_like(z)
    return {
        "real_z": val_cross_entropy(decoder, z, texts, tok, batch_size),
        "shuffled_z": val_cross_entropy(decoder, z_shuffled, texts, tok, batch_size),
        "zero_z": val_cross_entropy(decoder, z_zero, texts, tok, batch_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval", action="store_true", help="skip training, load saved decoder"
    )
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    cfg = DecoderConfig()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    ckpt_path = Path(cfg.out_dir) / "decoder.pt"
    if args.eval:
        decoder, tok = load_decoder(ckpt_path)
    else:
        decoder, tok, _ = train(cfg)

    encoder = load_encoder(cfg.encoder_run)

    # Load splits for evaluation and probing
    emb_tr, txt_tr = load_split("train", cfg.max_train_samples)
    z_tr = encode_embeddings(encoder, emb_tr)

    vs = val_split_name()
    if vs is None:
        raise ValueError("No validation split available for evaluation")
    emb_va, txt_va = load_split(vs, cfg.max_val_samples)
    z_va = encode_embeddings(encoder, emb_va)

    # Step 1: Run the BOW probe
    print(65 * "=")
    print("Running BOW probe on z...")
    probe_results = probe_bow(z_tr, txt_tr, z_va, txt_va, tok)
    print(probe_results)
    print(65 * "=")

    # Evaluation
    print("Evaluating reconstruction...")
    metrics = evaluate_reconstruction(decoder, tok, z_va, txt_va, gen_kwargs(cfg))
    print(f"Exact match:           {metrics['exact_match']:.4f}")
    print(f"Text similarity:       {metrics['text_similarity']:.4f}")
    print(f"Content word recall:   {metrics['content_word_recall']:.4f}")
    print(f"UNK rate (reference):  {metrics['unk_rate']:.4f}")
    print("Examples (reference -> reconstruction):")
    for ref, pred in metrics["examples"]:
        print(f"  ref : {ref!r}")
        print(f"  pred: {pred!r}")
        print()

    print(65 * "=")
    demo_prompts = [
        "Capital of France is",
        "def fib(n):",
        "2 + 2 equals",
        "Paris is known for",
    ]
    for prompt, out in zip(
        demo_prompts, reconstruct(encoder, decoder, tok, demo_prompts, gen_kwargs(cfg))
    ):
        print(f"{prompt!r} -> {out!r}")

    print(65 * "=")
    metrics = latent_usage(decoder, z_va, txt_va, tok)
    print(metrics)


if __name__ == "__main__":
    main()
