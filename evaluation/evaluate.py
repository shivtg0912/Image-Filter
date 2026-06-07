"""
Evaluation script for trained models.

Runs the model on the validation set and computes per-style metrics.

Usage:
    python -m evaluation.evaluate \
        --checkpoint experiments/multi_style_v1/checkpoints/best.pth \
        --config configs/default.yaml
"""

import argparse
import os
import sys

import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import MultiStyleDataset, STYLE_NAMES
from models.network import StyleTransferNet
from evaluation.metrics import evaluate_batch
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model.")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint.")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Device
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Model
    model = StyleTransferNet.from_config(config)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model = model.to(device)
    model.eval()

    # Evaluate per style
    data_cfg = config["data"]
    all_results = {}

    for style_id, style_name in STYLE_NAMES.items():
        print(f"\nEvaluating style: {style_name} (id={style_id})")

        dataset = MultiStyleDataset(
            root=data_cfg["root"],
            split=data_cfg["val_dir"],
            image_size=data_cfg["image_size"],
            is_training=False,
            fixed_style=style_name,
        )

        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=2,
        )

        style_metrics = {"psnr": [], "ssim": []}
        for inputs, targets, style_ids in tqdm(loader, desc=style_name):
            inputs = inputs.to(device)
            targets = targets.to(device)
            style_ids = style_ids.to(device)

            with torch.no_grad(), torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                outputs = model(inputs, style_ids)

            batch_metrics = evaluate_batch(outputs, targets, metrics=["psnr", "ssim"])
            for k, v in batch_metrics.items():
                style_metrics[k].append(v)

        # Average
        for k in style_metrics:
            avg = sum(style_metrics[k]) / max(1, len(style_metrics[k]))
            style_metrics[k] = avg

        all_results[style_name] = style_metrics
        print(f"  PSNR: {style_metrics['psnr']:.2f} dB")
        print(f"  SSIM: {style_metrics['ssim']:.4f}")

    # Summary
    print(f"\n{'='*40}")
    print("EVALUATION SUMMARY")
    print(f"{'='*40}")
    for style_name, metrics in all_results.items():
        print(f"  {style_name}: PSNR={metrics['psnr']:.2f}dB, SSIM={metrics['ssim']:.4f}")


if __name__ == "__main__":
    main()
