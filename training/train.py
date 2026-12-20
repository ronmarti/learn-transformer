"""Training entry point: python -m training.train --help"""

import argparse
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from training.data import DummyDataModule
from training.export import save_safetensors
from training.lit_module import LitClassifier


def parse_args() -> argparse.Namespace:
    """Read the settings that change most often between runs."""
    parser = argparse.ArgumentParser(
        description="Train the model.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--precision", default="32-true", help="e.g. 16-mixed or bf16-mixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="baseline", help="folder name under runs/")
    parser.add_argument("--resume", metavar="CKPT", help="checkpoint to continue training from")
    parser.add_argument(
        "--save-safetensors",
        action="store_true",
        help="also save the best model as best.safetensors, next to best.ckpt",
    )
    parser.add_argument("--fast-dev-run", action="store_true", help="run one batch as a smoke test")
    return parser.parse_args()


def main() -> None:
    """Train, then test the checkpoint with the lowest validation loss."""
    args = parse_args()
    L.seed_everything(args.seed, workers=True)
    # Faster matrix multiplication on recent NVIDIA GPUs at a negligible precision cost.
    torch.set_float32_matmul_precision("high")

    data = DummyDataModule(batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed)
    model = LitClassifier(
        input_dim=data.hparams.input_dim,
        num_classes=data.hparams.num_classes,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
    )
    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices="auto",
        precision=args.precision,
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        fast_dev_run=args.fast_dev_run,
        logger=TensorBoardLogger("runs", name=args.run_name, default_hp_metric=False),
        callbacks=[
            ModelCheckpoint(monitor="val/loss", mode="min", filename="best", save_last=True),
            EarlyStopping(monitor="val/loss", mode="min", patience=5),
            LearningRateMonitor(logging_interval="step"),
        ],
    )
    trainer.fit(model, datamodule=data, ckpt_path=args.resume)
    if not args.fast_dev_run:
        trainer.test(datamodule=data, ckpt_path="best")
        # With several GPUs, only the first process writes the file.
        if args.save_safetensors and trainer.is_global_zero:
            best_checkpoint = Path(trainer.checkpoint_callback.best_model_path)
            best_model = LitClassifier.load_from_checkpoint(best_checkpoint, map_location="cpu")
            output = best_checkpoint.with_suffix(".safetensors")
            save_safetensors(best_model, output)
            print(f"Saved {output}")


if __name__ == "__main__":
    main()
