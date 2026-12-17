import json

import numpy as np
import pytest
import torch
from transformers import T5TokenizerFast

from decision_model.config import T5_MODEL
from decision_model.data import IGNORE_INDEX, T5InversionDataset, make_train_val

N = 20


@pytest.fixture(scope="module")
def tokenizer():
    return T5TokenizerFast.from_pretrained(T5_MODEL)


@pytest.fixture
def files(tmp_path):
    emb = np.random.default_rng(0).standard_normal((N, 768)).astype(np.float32)
    emb_path = tmp_path / "emb.bin"
    emb.tofile(emb_path)
    jsonl = tmp_path / "pairs.jsonl"
    with open(jsonl, "w", encoding="utf-8") as f:
        f.writelines(
            json.dumps({"id": i, "text": f"sentence number {i}."}) + "\n"
            for i in range(N)
        )
    return emb, emb_path, jsonl


def test_rows_align_with_jsonl(files, tokenizer):
    emb, emb_path, jsonl = files
    ds = T5InversionDataset(emb_path, jsonl, tokenizer, max_length=32)
    item = ds[7]
    assert torch.equal(item["emb"], torch.from_numpy(emb[7]))
    real_ids = item["labels"][item["attention_mask"].bool()]
    assert tokenizer.decode(real_ids, skip_special_tokens=True) == "sentence number 7."


def test_padding_positions_are_ignored_in_labels(files, tokenizer):
    _, emb_path, jsonl = files
    ds = T5InversionDataset(emb_path, jsonl, tokenizer, max_length=64)
    item = ds[0]
    pad_positions = item["attention_mask"] == 0
    assert pad_positions.any(), "test needs at least one padded position"
    assert (item["labels"][pad_positions] == IGNORE_INDEX).all()
    assert (item["labels"][~pad_positions] != IGNORE_INDEX).all()


def test_trailing_rows_are_ignored(files, tokenizer):
    _emb, emb_path, jsonl = files
    with open(emb_path, "ab") as f:
        np.zeros((3, 768), dtype=np.float32).tofile(f)
    ds = T5InversionDataset(emb_path, jsonl, tokenizer, max_length=32)
    assert len(ds) == N
    assert ds.trailing_rows == 3


def test_too_few_embedding_rows_raises(tmp_path, files, tokenizer):
    emb, _, jsonl = files
    short = tmp_path / "short.bin"
    emb[:-1].tofile(short)
    with pytest.raises(ValueError, match="rows"):
        T5InversionDataset(short, jsonl, tokenizer, max_length=32)


def test_non_identity_ids_raise(tmp_path, files, tokenizer):
    _, emb_path, _ = files
    bad = tmp_path / "bad.jsonl"
    with open(bad, "w", encoding="utf-8") as f:
        f.writelines(
            json.dumps({"id": N - 1 - i, "text": f"s{i}."}) + "\n" for i in range(N)
        )
    with pytest.raises(ValueError, match="identity"):
        T5InversionDataset(emb_path, bad, tokenizer, max_length=32)


def test_split_is_disjoint_complete_and_deterministic(files, tokenizer):
    _, emb_path, jsonl = files
    ds = T5InversionDataset(emb_path, jsonl, tokenizer, max_length=32)
    train_a, val_a = make_train_val(ds, val_frac=0.2, seed=1)
    _train_b, val_b = make_train_val(ds, val_frac=0.2, seed=1)
    assert set(train_a.indices).isdisjoint(val_a.indices)
    assert sorted(train_a.indices + val_a.indices) == list(range(N))
    assert val_a.indices == val_b.indices
