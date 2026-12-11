import requests

from vae.config import embed_config


def get_embeddings(texts: list[str]) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), embed_config.BATCH_SIZE):
        batch = texts[start : start + embed_config.BATCH_SIZE]
        payload: dict[str, str | list[str]] = {
            "model": embed_config.MODEL,
            "input": batch,
        }

        try:
            res = requests.post(
                embed_config.OLLAMA_EMBED_URL,
                json=payload,
                timeout=embed_config.REQUEST_TIMEOUT,
            )
        except requests.ReadTimeout:
            raise requests.ReadTimeout(
                f"[TOKENIZER] Ollama embedding timeout after {embed_config.REQUEST_TIMEOUT}s.\n",
                "Hint: Reduce BATCH_SIZE in `config.py`",
            )
        res.raise_for_status()
        data = res.json()
        vec = data.get("embeddings") if isinstance(data, dict) else None

        if len(vec) != len(batch):
            raise ValueError("[TOKENISER] len(vectors) != BATCH_SIZE")
        embeddings.extend(vec)
    return embeddings


def get_embedding(text: str) -> list[float]:
    return get_embeddings([text])[0]
