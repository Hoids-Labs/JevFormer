import torch

from vae.config import train_config


def _check_embeddings(
    texts: list[str],
    vectors: list[list[float]] | None,
    input_dim: int,
) -> bool:
    if not vectors:
        raise ValueError(f"[train] embeddings not created for {texts}")
    if len(vectors) != len(texts):
        raise ValueError(f"[train] Some vectors couldn't be generated for {texts}")
    
    dim = len(vectors[0])
    if dim == 0 or any(len(vector) != dim for vector in vectors):
        raise ValueError("[tokenizer] vectors of inconsistent dims")
    if input_dim != dim:
        raise ValueError(f"Embedding dim changed from {input_dim} to {dim}")
    
    vectors = torch.as_tensor(vectors, dtype=torch.float32, device=train_config.device)
    if vectors.shape != (len(texts), dim):
        raise ValueError("expected flat embedding vectors")
    