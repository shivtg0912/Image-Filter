"""
Export trained model to ONNX format.

Usage:
    # Per-style export (recommended for NPU deployment)
    python scripts/export_onnx.py \
        --checkpoint experiments/multi_style_v1/checkpoints/best.pth \
        --output exports/ \
        --mode per-style

    # Unified export (single model, style_id as input)
    python scripts/export_onnx.py \
        --checkpoint best.pth \
        --output exports/ \
        --mode unified
"""

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import STYLE_MAP
from models.network import StyleTransferNet
from models.onnx_utils import export_to_onnx
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX.")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="exports/", help="Output directory.")
    parser.add_argument(
        "--mode", default="per-style",
        choices=["per-style", "unified"],
        help="Export mode: per-style (one .onnx per style) or unified (single model)."
    )
    parser.add_argument("--input-height", type=int, default=512)
    parser.add_argument("--input-width", type=int, default=512)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-validate", action="store_true")

    args = parser.parse_args()

    # Load config and model
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    model = StyleTransferNet.from_config(config)
    load_checkpoint(args.checkpoint, model, device="cpu")
    model.eval()

    input_size = (1, 3, args.input_height, args.input_width)
    os.makedirs(args.output, exist_ok=True)

    print(f"Export mode: {args.mode}")
    print(f"Input size: {input_size}")
    print(f"Opset version: {args.opset}")

    if args.mode == "per-style":
        # Export one model per style
        for style_name, style_id in STYLE_MAP.items():
            output_path = os.path.join(args.output, f"style_{style_name}.onnx")
            print(f"\nExporting {style_name} (id={style_id})...")

            export_to_onnx(
                model=model,
                output_path=output_path,
                style_id=style_id,
                input_size=input_size,
                opset_version=args.opset,
                validate=not args.no_validate,
            )

    elif args.mode == "unified":
        output_path = os.path.join(args.output, "style_transfer_unified.onnx")
        print(f"\nExporting unified model...")

        export_to_onnx(
            model=model,
            output_path=output_path,
            style_id=None,  # Keep style_id as dynamic input
            input_size=input_size,
            opset_version=args.opset,
            validate=not args.no_validate,
        )

    print(f"\nExport complete! Models saved to: {args.output}")


if __name__ == "__main__":
    main()
