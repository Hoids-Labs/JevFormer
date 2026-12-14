from pathlib import Path

import torch
from tqdm import tqdm

from vae.data_loader import load_data
from vae.tokenizer import get_embeddings


def precompute(
    save_dir: str = "data/precomputed_embeds",
    batch_size: int = 512,  # Matches your new Ollama BATCH_SIZE
    limit: int | None = 10000,  # NEW: Limit samples per split for testing
):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    data = load_data()

    for split in ["train", "validation", "test"]:
        if split not in data:
            continue

        dataset = data[split]
        texts = dataset["text"]

        # Apply limit
        if limit is not None:
            texts = texts[:limit]
            print(f"[Precompute] Limiting '{split}' split to {limit} samples.")

        all_embeds = []

        # Disable gradients for inference (saves memory & speeds up PyTorch operations)
        with torch.no_grad():
            for i in tqdm(
                range(0, len(texts), batch_size), desc=f"Precomputing {split}"
            ):
                batch_texts = texts[i : i + batch_size]
                batch_embeds = get_embeddings(batch_texts)

                # Convert to tensor and immediately move to CPU to prevent VRAM OOM
                batch_tensor = torch.tensor(
                    batch_embeds, dtype=torch.float32, device="cpu"
                )
                all_embeds.append(batch_tensor)

        if all_embeds:
            split_embeds = torch.cat(all_embeds, dim=0)
            torch.save(split_embeds, save_path / f"{split}_embeds.pt")
            print(f"✅ Saved {split} embeddings: {split_embeds.shape}")
        else:
            print(f"⚠️ No data processed for {split}")


if __name__ == "__main__":
    # Run with 10k limit first to test speed
    precompute(limit=10000, batch_size=512)
