import hashlib
import os
import re
import unicodedata
from multiprocessing import Pool

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

OUT_DIR = "data/cleaned_wikimedia/data"
SHARD_SIZE = 50_000  # rows per Parquet shard
MIN_WORDS = 100  # drop stubs shorter than this
TRAIN_FRAC = 0.9
NUM_WORKERS = max(1, os.cpu_count() - 1)
LOG_EVERY = 100_000

STOP_SECTIONS = {
    "references",
    "external links",
    "see also",
    "further reading",
    "notes",
    "bibliography",
    "sources",
    "footnotes",
    "citations",
    "works cited",
    "reading list",
    "gallery",
    "publications",
}


# ---------------- Cleaning (runs in worker processes) ----------------
def normalize_unicode(text):
    return unicodedata.normalize("NFKC", text)


def remove_markers(text):
    text = re.sub(
        r"\[(?:\d+|[a-z]|citation needed|edit|note \d+)\]",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"&nbsp;|&amp;", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text


def truncate_at_stop_section(text):
    kept = []
    for line in text.split("\n"):
        if line.strip().lower().rstrip(":") in STOP_SECTIONS:
            break
        kept.append(line)
    return "\n".join(kept)


def drop_trailing_nonprose(text):
    lines = [l.strip() for l in text.split("\n")]
    while lines:
        last = lines[-1]
        if not last or len(last) < 80 and not re.search(r'[.!?"\')\]]$', last):
            lines.pop()
        else:
            break
    return "\n".join(lines)


def drop_low_prose_paragraphs(text, min_alpha_ratio=0.6):
    kept = []
    for para in text.split("\n\n"):
        chars = [c for c in para if not c.isspace()]
        if not chars:
            continue
        alpha = sum(c.isalpha() for c in chars) / len(chars)
        if alpha >= min_alpha_ratio:
            kept.append(para)
    return "\n\n".join(kept)


def normalize_whitespace(text):
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text(text):
    text = normalize_unicode(text)
    text = remove_markers(text)
    text = truncate_at_stop_section(text)
    text = drop_trailing_nonprose(text)
    text = drop_low_prose_paragraphs(text)
    text = normalize_whitespace(text)
    return text


def process_row(row):
    """Runs in a worker. Returns a dict, or None if the article should be dropped."""
    title = row["title"]
    if "(disambiguation)" in title.lower():
        return None
    cleaned = clean_text(row["text"])
    if len(cleaned.split()) < MIN_WORDS:
        return None
    return {
        "id": row["id"],
        "url": row["url"],
        "title": title,
        "text": cleaned,
    }


def assign_split(article_id):
    bucket = int(hashlib.md5(str(article_id).encode()).hexdigest(), 16) % 100
    return "train" if bucket < TRAIN_FRAC * 100 else "validation"


# ---------------- Sharded Parquet writing ----------------
class ShardWriter:
    """Buffers rows per split and flushes a Parquet shard whenever the buffer fills."""

    def __init__(self, out_dir, shard_size):
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.buffers = {"train": [], "validation": []}
        self.counts = {"train": 0, "validation": 0}
        self.shard_idx = {"train": 0, "validation": 0}

    def add(self, split, record):
        self.buffers[split].append(record)
        if len(self.buffers[split]) >= self.shard_size:
            self._flush(split)

    def _flush(self, split):
        rows = self.buffers[split]
        if not rows:
            return
        table = pa.Table.from_pylist(rows)
        path = os.path.join(
            self.out_dir, f"{split}-{self.shard_idx[split]:05d}.parquet"
        )
        pq.write_table(table, path)
        self.counts[split] += len(rows)
        self.shard_idx[split] += 1
        self.buffers[split] = []

    def close(self):
        for split in self.buffers:
            self._flush(split)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", streaming=True)
    stream = ds["train"]

    writer = ShardWriter(OUT_DIR, SHARD_SIZE)
    seen_hashes = set()  # 16-byte digests keep memory manageable for ~6M articles
    total_in = 0
    total_kept = 0
    total_dupes = 0

    # Workers clean texts in parallel; results come back in input order
    with Pool(NUM_WORKERS) as pool:
        for result in pool.imap(process_row, stream, chunksize=64):
            total_in += 1
            if total_in % LOG_EVERY == 0:
                print(
                    f"seen={total_in:,} kept={total_kept:,} dupes={total_dupes:,}",
                    flush=True,
                )

            if result is None:
                continue

            digest = hashlib.blake2b(result["text"].encode(), digest_size=16).digest()
            if digest in seen_hashes:
                total_dupes += 1
                continue
            seen_hashes.add(digest)

            split = assign_split(result["id"])
            writer.add(split, result)
            total_kept += 1

    writer.close()

    print("\nDone.")
    print(f"Articles read:     {total_in:,}")
    print(f"Articles kept:     {total_kept:,}")
    print(f"Exact duplicates:  {total_dupes:,}")
    print(f"Train rows:        {writer.counts['train']:,}")
    print(f"Validation rows:   {writer.counts['validation']:,}")


if __name__ == "__main__":
    main()
