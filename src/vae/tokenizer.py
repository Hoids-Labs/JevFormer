import requests
from tqdm import tqdm

from vae.config import embed_config


def get_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    embeddings: list[list[float]] = []
    for start in tqdm(
        range(0, len(texts), embed_config.BATCH_SIZE),
        desc="Embedding",
        unit="batch",
        leave=False,
    ):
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
                f"[TOKENIZER] Ollama timeout after {embed_config.REQUEST_TIMEOUT}s.\n"
                "Hint: Reduce BATCH_SIZE in `config.py` or check if Ollama is using CPU."
            )

        res.raise_for_status()
        data = res.json()
        vec = data.get("embeddings")

        if not vec or len(vec) != len(batch):
            raise ValueError(
                f"[TOKENIZER] Expected {len(batch)} vectors, got {len(vec) if vec else 0}"
            )

        embeddings.extend(vec)
    return embeddings


def get_embedding(text: str) -> list[float]:
    return get_embeddings([text])[0]


if __name__ == "__main__":
    prompt = "Capital of France is"
    tok = get_embedding(prompt)

    print(len(tok))
    print(tok[0])

    prompts = ["Robotics software engineering", "Capital of France is"]
    toks = get_embeddings(prompts)
    print(len(toks))
    print(len(toks[0]), len(toks[1]))
    print(toks[0][0])
    print(toks[1][0])
