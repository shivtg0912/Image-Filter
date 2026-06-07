"""
Training entry point CLI.

Usage:
    python -m training.train --config configs/default.yaml
    python -m training.train --config configs/default.yaml --resume experiments/multi_style_v1/checkpoints/best.pth
    python -m training.train --config configs/default.yaml --epochs 50 --batch-size 4
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import yaml

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import create_dataloaders
from models.network import StyleTransferNet
from training.trainer import Trainer


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(
        description="Train multi-style image translation model."
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to configuration YAML file."
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from."
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs."
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch size."
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate."
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Limit dataset size (for smoke tests)."
    )
    parser.add_argument(
        "--no-amp", action="store_true",
        help="Disable mixed-precision training."
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device to train on (cuda/cpu). Auto-detected if not set."
    )

    args = parser.parse_args()

    # --- Load configuration ---
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # --- Apply CLI overrides ---
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["lr"] = args.lr
    if args.resume is not None:
        config["checkpoint"]["resume"] = args.resume
    if args.no_amp:
        config["training"]["amp"] = False

    # --- Seed ---
    seed = config.get("experiment", {}).get("seed", 42)
    set_seed(seed)
    print(f"Random seed: {seed}")

    # --- Device ---
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("WARNING: Training on CPU (this will be very slow)")

    # --- Data ---
    print("\nLoading datasets...")
    train_loader, val_loader = create_dataloaders(config)
    print(f"  Train: {len(train_loader.dataset)} samples, {len(train_loader)} batches")
    print(f"  Val: {len(val_loader.dataset)} samples, {len(val_loader)} batches")

    # --- Model ---
    print("\nBuilding model...")
    model = StyleTransferNet.from_config(config)
    param_counts = model.count_parameters()
    print(f"  Total parameters: {param_counts['total']:,}")
    print(f"  Encoder: {param_counts['encoder']:,}")
    print(f"  Style conditioner: {param_counts['style_conditioner']:,}")
    print(f"  Bottleneck: {param_counts['bottleneck']:,}")
    print(f"  Decoder: {param_counts['decoder']:,}")

    # --- Train ---
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )

    trainer.train()


if __name__ == "__main__":
    main()
