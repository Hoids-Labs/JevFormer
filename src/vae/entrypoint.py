import argparse
from pathlib import Path

from vae.config import LikelihoodType, LossType, encoder_checkpoint_dir, train_config
from vae.loss_function import default_loss
from vae.train_encoder import train


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the text embedding VAE.")

    parser.add_argument(
        "--epochs",
        type=int,
        default=train_config.epochs,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size", type=int, default=train_config.batch_size, help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=train_config.lr, help="Learning rate"
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=train_config.hidden_dim,
        help="Hidden layer dimension",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=train_config.latent_dim,
        help="Latent space dimension",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=train_config.beta,
        help="KL divergence weight (beta-VAE)",
    )
    parser.add_argument(
        "--likelihood-type",
        type=str,
        choices=["gaussian", "bernoulli"],
        default=train_config.likelihood_type,
        help="Decoder likelihood type",
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        choices=["default", "cosine_anti_collapse", "kl_only"],
        default=getattr(train_config, "loss_type", "cosine_anti_collapse"),
        help="Loss objective to use during training",
    )
    parser.add_argument(
        "--cosine-weight",
        type=float,
        default=getattr(train_config, "cosine_weight", 0.5),
        help="Weight for cosine distance reconstruction term",
    )
    parser.add_argument(
        "--diversity-weight",
        type=float,
        default=getattr(train_config, "diversity_weight", 0.05),
        help="Weight for batch latent diversity anti-collapse term",
    )
    parser.add_argument(
        "--free-bits",
        type=float,
        default=getattr(train_config, "free_bits", 0.0),
        help="Minimum KL floor per latent dimension",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=train_config.device,
        help="Device (e.g., cpu, cuda, mps)",
    )
    parser.add_argument(
        "--seed", type=int, default=train_config.seed, help="Random seed"
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=train_config.max_train_samples,
        help="Cap number of training samples",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=train_config.max_val_samples,
        help="Cap number of validation samples",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=train_config.checkpoint_dir,
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--checkpoint-every-epoch",
        type=int,
        default=train_config.checkpoint_every_epoch,
        help="Save checkpoint every N epochs",
    )
    # parser.add_argument(
    #     "--resume-from",
    #     type=Path,
    #     default=train_config.resume_from,
    #     help="Path to checkpoint file to resume from",
    # )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Direct path to a checkpoint file",
    )
    group.add_argument(
        "--resume-run",
        type=int,
        default=None,
        metavar="N",
        help="Run number; resolves to encoder_checkpoint_dir/run_N/latest.pt",
    )
    parser.add_argument(
        "--no-shuffle-train",
        action="store_true",
        help="Disable shuffling of training data",
    )

    return parser.parse_args()


def _apply_cli_overrides(args: argparse.Namespace) -> None:
    likelihood: LikelihoodType = args.likelihood_type
    loss_type: LossType = args.loss_type

    # Re-validate through TrainingConfig so field and model validators run
    updated = train_config.model_copy(
        update={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
            "latent_dim": args.latent_dim,
            "beta": args.beta,
            "likelihood_type": likelihood,
            "loss_type": loss_type,
            "cosine_weight": args.cosine_weight,
            "diversity_weight": args.diversity_weight,
            "free_bits": args.free_bits,
            "device": args.device,
            "seed": args.seed,
            "max_train_samples": args.max_train_samples,
            "max_val_samples": args.max_val_samples,
            "checkpoint_dir": args.checkpoint_dir,
            "checkpoint_every_epoch": args.checkpoint_every_epoch,
            "resume_from": args.resume_from,
            "shuffle_train": not args.no_shuffle_train,
        }
    )
    for field_name in type(train_config).model_fields:
        setattr(train_config, field_name, getattr(updated, field_name))


def main() -> None:
    args = _parse_args()
    if args.resume_run is not None:
        args.resume_from = (
            encoder_checkpoint_dir / f"run_{args.resume_run}" / "latest.pt"
        )

    _apply_cli_overrides(args)
    history = train(loss_fn=default_loss)
    if history:
        final = history[-1]
        summary = ", ".join(
            f"{k}={v:.6f}" if k != "epoch" else f"{k}={int(v)}"
            for k, v in final.items()
        )
        print(f"[DONE] Final metrics: {summary}")


if __name__ == "__main__":
    main()
