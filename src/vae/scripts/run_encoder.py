import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torchinfo import summary  # noqa: F401

from vae.config import device, encoder_checkpoint_dir
from vae.model import VAE
from vae.tokenizer import get_embeddings
from vae.utils import _check_embeddings


def load_model(ckpt_path: Path, device: str = device) -> VAE:
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_cfg = checkpoint.get("model_config")
    model = VAE(**model_cfg).to(device)
    # The x_mean and x_std buffers are automatically loaded here via state_dict
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def run(model: VAE, prompt: str) -> str:
    texts = [prompt]
    raw_embeds = get_embeddings(texts)
    _check_embeddings(texts, raw_embeds, input_dim=model.input_dim)
    x = torch.as_tensor(raw_embeds, device=device, dtype=torch.float32)

    # 1. Standardize inputs using model buffers before encoding
    x_norm = model.normalize(x)

    with torch.no_grad():
        mu, log_var = model.encode(x_norm)
        z = model.sample(mu, log_var)
        recon_x_norm = model.decode(z)

    # 2. Denormalize reconstruction to compare against raw x
    recon_x = model.denormalize(recon_x_norm)

    return json.dumps(
        {
            "prompt": prompt,
            "x": x,
            "mu": mu,
            "log_var": log_var,
            "z": z,
            "recon_x": recon_x,
            "extras": {
                "x_shape": tuple(x.shape),
                "mu": {"shape": tuple(mu.shape), "norm": f"{mu.norm().item():.6f}"},
                "log_var": {
                    "shape": tuple(log_var.shape),
                    "mean": f"{log_var.mean().item():.6f}",
                },
                "z": {"shape": tuple(z.shape), "norm": f"{z.norm().item():.6f}"},
                "recon_x": {
                    "shape": tuple(recon_x.shape),
                    "norm": f"{recon_x.norm().item():.6f}",
                },
            },
        },
        indent=2,
        default=str,
    )


def eval_retrieval(model: VAE, prompts: list[str], device: str) -> None:
    """
    Evaluates the model's ability to retrieve the original prompt embedding
    from the decoded latent representation (mu).
    """
    print("\n" + "=" * 65)
    print("Running Retrieval Evaluation...")

    raw_embeds = get_embeddings(prompts)
    xs = torch.as_tensor(raw_embeds, device=device, dtype=torch.float32)
    xs_norm = model.normalize(xs)

    with torch.no_grad():
        mu, _ = model.encode(xs_norm)
        recon_norm = model.decode(mu)
        recon = model.denormalize(recon_norm)

    # Compute pairwise cosine similarity: (N, N)
    # sims[i, j] is the similarity between the reconstruction of prompt i and the raw embedding of prompt j
    sims = F.cosine_similarity(
        recon.unsqueeze(1),  # (N, 1, D)
        xs.unsqueeze(0),  # (1, N, D)
        dim=-1,
    )

    N = len(prompts)
    targets = torch.arange(N, device=device)

    # Top-1 Accuracy
    top1_correct = (sims.argmax(dim=1) == targets).float().mean().item()

    # Top-5 Accuracy
    k = min(5, N)
    _, topk_indices = sims.topk(k, dim=1)
    topk_correct = (
        (topk_indices == targets.unsqueeze(1)).any(dim=1).float().mean().item()
    )

    chance_level = 1.0 / N

    print(f"Number of prompts: {N}")
    print(f"Chance level (Top-1): {chance_level:.4f} ({chance_level * 100:.2f}%)")
    print(f"Top-1 Accuracy: {top1_correct:.4f} ({top1_correct * 100:.2f}%)")
    print(f"Top-5 Accuracy: {topk_correct:.4f} ({topk_correct * 100:.2f}%)")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    RUN_NUM = input("Enter RUN_NUM: ")
    cp_path = encoder_checkpoint_dir / f"run_{RUN_NUM}" / "latest.pt"

    if not cp_path.exists() or not cp_path.is_file():
        raise FileNotFoundError(
            f"[ERROR] This checkpoint path does NOT exists\n ({cp_path}) -- NOT FOUND"
        )

    model = load_model(cp_path)
    # print(model)
    # summary(model)

    print(65 * "=")
    # res: dict[str, str] = run(model, prompt="Capital of France is")
    # print(res)

    prompts = [
        "The capital of France is",
        "The mitochondria is",
        "def fib(n):",
        "Paris is known for",
        "2 + 2 equals",
        "what is kinematics",
        "Rain hammered against the tin roof while the old radio crackled with static from a distant station.",
        "Honestly, I thought the movie was way too long, though the ending surprised me!",
        '{"event": "user_signup", "status": 201, "region": "eu-west-1", "retries": 0}',
        "SELECT user_id, COUNT(*) FROM orders WHERE created_at >= '2026-01-01' GROUP BY user_id;",
        "Summarize the key trade-offs between eventual consistency and strong consistency in distributed databases.",
        "La lluvia en Sevilla es una maravilla, pero hoy hace demasiado calor.",
        "Error 504: Gateway Timeout at /api/v2/checkout (upstream 10.0.4.12:8080 after 3000ms)",
        "42",
        "The quick brown fox jumps over the lazy dog.",
        "Explain the theory of general relativity in simple terms.",
        "Write a Python function to calculate the factorial of a number recursively.",
        "What are the main differences between TCP and UDP?",
        "In a galaxy far, far away...",
        "To be, or not to be, that is the question:",
        "Calculate the derivative of x^3 + 2x^2 - 5x + 3.",
        "Translate 'Hello, how are you?' to Japanese.",
        "What is the chemical formula for water?",
        "Describe the process of photosynthesis.",
        "Who wrote 'Pride and Prejudice'?",
        "Explain the concept of object-oriented programming.",
        "What is the time complexity of binary search?",
        "Write a SQL query to find the second highest salary from the Employee table.",
        "What are the three branches of the US government?",
        "Describe the water cycle.",
        "What is the speed of light in a vacuum?",
        "Explain the difference between machine learning and deep learning.",
        "Write a regex to match an email address.",
        "What is the capital of Australia?",
        "Describe the plot of 'The Lord of the Rings'.",
        "What is the Pythagorean theorem?",
        "Explain the concept of supply and demand in economics.",
        "Write a bash script to find all files larger than 100MB.",
        "What is the boiling point of water at sea level?",
        "Describe the structure of a DNA molecule.",
        "What is the difference between a stack and a queue?",
        "Explain the principle of conservation of energy.",
        "Write a Python class for a binary search tree.",
        "What is the capital of Japan?",
        "Describe the symptoms of the common cold.",
        "What is the formula for the area of a circle?",
        "Explain the concept of inflation.",
        "Write a CSS snippet to center a div horizontally and vertically.",
        "What is the largest planet in our solar system?",
        "Describe the process of cellular respiration.",
        "What is the difference between a compiler and an interpreter?",
        "Explain the theory of evolution by natural selection.",
        "Write a JavaScript function to reverse a string.",
        "What is the capital of Brazil?",
        "Describe the structure of the Earth's atmosphere.",
        "What is the formula for kinetic energy?",
        "Explain the concept of GDP.",
        "Write a Python function to check if a string is a palindrome.",
        "What is the smallest prime number?",
        "Describe the process of blood circulation in the human body.",
        "What is the difference between RAM and ROM?",
        "Explain the concept of gravity.",
        "Write a SQL query to join two tables on a common column.",
        "What is the capital of Canada?",
        "Describe the process of digestion.",
        "What is the formula for potential energy?",
        "Explain the concept of unemployment.",
        "Write a Python function to sort a list using bubble sort.",
        "What is the largest ocean on Earth?",
        "Describe the process of mitosis.",
        "What is the difference between HTTP and HTTPS?",
        "Explain the concept of photosynthesis.",
        "Write a C++ program to print 'Hello World'.",
        "What is the capital of Germany?",
        "Describe the process of meiosis.",
        "What is the formula for the volume of a sphere?",
        "Explain the concept of interest rates.",
        "Write a Python function to find the maximum value in a list.",
        "What is the highest mountain in the world?",
        "Describe the process of protein synthesis.",
        "¿Cuál es la capital de España?",
        "Quelle est la capitale de la France?",
        "Was ist die Hauptstadt von Deutschland?",
        "Qual é a capital do Brasil?",
        "Какая столица России?",
        "Wat is de hoofdstad van Nederland?",
        "Analyze the geopolitical implications of climate change on coastal cities.",
        "Compare and contrast the philosophies of Kant and Nietzsche.",
        "Evaluate the impact of social media on modern political discourse.",
        "Discuss the ethical considerations of artificial intelligence in healthcare.",
        "Explain the historical significance of the Industrial Revolution.",
        "Describe the architectural features of Gothic cathedrals.",
        "Analyze the themes of alienation in Kafka's 'The Metamorphosis'.",
        "Discuss the economic consequences of quantitative easing.",
        "Explain the role of the United Nations in maintaining global peace.",
        "Summarize the plot and themes of Gabriel García Márquez's 'One Hundred Years of Solitude'.",
    ]

    # 1. Run the new Retrieval Evaluation
    eval_retrieval(model, prompts, device)

    # 2. Run the Latent Spread Diagnostics
    xs = torch.as_tensor(get_embeddings(prompts), device=device, dtype=torch.float32)

    xs_norm = model.normalize(xs)  # Standardize inputs
    with torch.no_grad():
        mu, log_var = model.encode(xs_norm)

    # Compute per-dimension std across prompts, then average across dimensions
    mu_spread = mu.std(dim=0).mean().item()
    input_spread = xs_norm.std(dim=0).mean().item()

    # The ratio tells us how much the latent space spreads out relative to the input space
    ratio = mu_spread / input_spread if input_spread > 0 else float("nan")

    print(f"Number of prompts: {len(prompts)}")
    print(f"mean std of mu across prompts (latent spread): {mu_spread:.6f}")
    print(f"mean std of normalized x across prompts (input spread): {input_spread:.6f}")
    print(f"Ratio (mu spread / input spread): {ratio:.6f}")
    print(f"mean posterior variance: {log_var.exp().mean().item():.6f}")
