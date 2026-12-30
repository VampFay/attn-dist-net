from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Literal, cast

# Suppress runtime version-check HTTP calls from albumentations in offline/sandboxed runs.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from src.apple_silicon import detect_apple_silicon, optimize_mps_training_args  # noqa: E402
from src.config import Config, seed_everything, select_device  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.training.data import build_dataloaders  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Attn-Dist-Net on prepared PanNuke arrays")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume, usually last_model.pt")
    parser.add_argument(
        "--init-from",
        type=Path,
        help="Warm-start model weights from a checkpoint with fresh optimizer/schedule",
    )
    parser.add_argument("--type-loss-weight", type=float, default=None)
    parser.add_argument("--class-weighted-type-loss", action="store_true")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder", default="efficientnet-b0")
    parser.add_argument(
        "--model",
        choices=["attn-dist", "hover-attn-dist", "hover-attn-v4", "unet", "unetplusplus"],
        default="attn-dist",
    )
    parser.add_argument("--offline", action="store_true", help="Do not download pretrained weights")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_v2"))
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=20,
        help="Validation epochs without improvement; 0 disables early stopping",
    )
    parser.add_argument(
        "--distance-activation", choices=["identity", "sigmoid"], default="sigmoid"
    )
    parser.add_argument("--distance-background-weight", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--decoder-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument(
        "--selection-metric",
        choices=["iou", "pq", "mpq", "combined"],
        default="iou",
    )
    parser.add_argument("--weighted-sampling", action="store_true")
    parser.add_argument("--pathology-aug", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed precision (auto-enabled with bfloat16 on Apple Silicon MPS)",
    )
    parser.add_argument(
        "--val-pq-every",
        type=int,
        default=1,
        help="Run watershed + PQ validation every N epochs (loss/Dice/IoU still run every epoch)",
    )
    parser.add_argument(
        "--val-pq-start-epoch",
        type=int,
        default=0,
        help="Defer expensive watershed PQ validation until this 0-indexed epoch",
    )
    parser.add_argument(
        "--encoder-freeze-epochs",
        type=int,
        default=0,
        help="Freeze pretrained encoder weights for the first N epochs to warm up decoder heads",
    )
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="Use NHWC channels-last memory format for faster Conv2d on MPS/CUDA",
    )
    parser.add_argument(
        "--log-every-n-steps",
        type=int,
        default=20,
        help="Synchronize and log training loss every N optimizer steps to avoid MPS stalls",
    )
    parser.add_argument(
        "--mps-memory-fraction",
        type=float,
        default=0.0,
        help="Optional MPS driver memory cap fraction in [0, 1] (0 = auto/default)",
    )
    parser.add_argument(
        "--no-m4-auto",
        action="store_true",
        help="Disable automatic Apple Silicon MPS micro-batch, mmap worker, and bfloat16 tuning",
    )
    parser.add_argument(
        "--no-thermal-guard",
        action="store_true",
        help="Disable macOS epoch-boundary thermal pressure cooldown",
    )
    parser.add_argument(
        "--no-prevent-sleep",
        action="store_true",
        help="Do not hold a caffeinate idle-sleep assertion during MPS training",
    )
    return parser.parse_args(argv)


def build_training_config(args: argparse.Namespace) -> Config:
    device = select_device()
    batch_size = int(args.batch_size)
    grad_accum_steps = int(args.grad_accum_steps)
    num_workers = int(args.num_workers)
    amp = bool(args.amp)
    mps_memory_fraction = float(args.mps_memory_fraction)

    if not args.no_m4_auto and device.type == "mps":
        profile = detect_apple_silicon(device)
        batch_size, grad_accum_steps, num_workers, amp, mps_memory_fraction = (
            optimize_mps_training_args(
                batch_size=batch_size,
                grad_accum_steps=grad_accum_steps,
                num_workers=num_workers,
                amp=amp,
                mps_memory_fraction=mps_memory_fraction,
                profile=profile,
            )
        )

    return Config(
        epochs=args.epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        encoder=args.encoder,
        model_name=args.model,
        encoder_weights=None if args.offline else "imagenet",
        output_dir=args.output_dir,
        early_stopping_patience=args.early_stopping_patience,
        distance_activation=cast(Literal["identity", "sigmoid"], args.distance_activation),
        distance_background_weight=args.distance_background_weight,
        warmup_epochs=args.warmup_epochs,
        decoder_lr_multiplier=args.decoder_lr_multiplier,
        ema_decay=args.ema_decay,
        selection_metric=cast(Literal["iou", "pq", "mpq", "combined"], args.selection_metric),
        weighted_sampling=args.weighted_sampling,
        type_loss_weight=1.0 if args.type_loss_weight is None else args.type_loss_weight,
        class_weighted_type_loss=args.class_weighted_type_loss,
        pathology_aug=args.pathology_aug,
        num_workers=num_workers,
        amp=amp,
        val_pq_every=args.val_pq_every,
        val_pq_start_epoch=args.val_pq_start_epoch,
        encoder_freeze_epochs=args.encoder_freeze_epochs,
        channels_last=args.channels_last,
        log_every_n_steps=args.log_every_n_steps,
        mps_memory_fraction=mps_memory_fraction,
        thermal_guard=not args.no_thermal_guard,
        prevent_sleep=not args.no_prevent_sleep,
        device=device,
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = build_training_config(args)
    config.setup_dirs()
    seed_everything(config.seed)
    model = build_model(
        config.model_name, config.encoder, config.encoder_weights, num_classes=config.num_classes
    )
    if args.init_from and not args.resume:
        import torch
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state, strict=True)
        logging.getLogger(__name__).info("Warm-started model weights from %s", args.init_from)
    trainer = Trainer(config, model, build_dataloaders(config))
    if args.resume:
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
