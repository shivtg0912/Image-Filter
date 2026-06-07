"""
PyTorch inference for single and batch image stylization.

Usage:
    python -m inference.predict \
        --input photo.jpg \
        --style sketch \
        --checkpoint experiments/multi_style_v1/checkpoints/best.pth \
        --output sketch_result.jpg

    python -m inference.predict \
        --input-dir photos/ \
        --style watercolor \
        --checkpoint best.pth \
        --output-dir watercolor_results/
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import STYLE_MAP
from models.network import StyleTransferNet
from utils.checkpoint import load_checkpoint
from utils.io import load_image_cv2, save_image_cv2, tensor_to_numpy
from utils.transforms import InferenceTransform


def predict_single(
    model: StyleTransferNet,
    image: np.ndarray,
    style: str,
    device: torch.device,
    image_size: Optional[int] = None,
) -> np.ndarray:
    """
    Stylize a single image.

    Args:
        model: Trained StyleTransferNet in eval mode.
        image: (H, W, 3) uint8 RGB numpy array.
        style: Style name ("sketch" or "watercolor").
        device: Torch device.
        image_size: Resize input to this size. None = keep original.

    Returns:
        (H, W, 3) uint8 RGB stylized image.
    """
    model.eval()

    style_id = STYLE_MAP[style]

    # Transform
    transform = InferenceTransform(image_size=image_size)
    input_tensor = transform(image).to(device)  # (1, 3, H, W)
    style_tensor = torch.tensor([style_id], device=device)

    # Inference
    with torch.no_grad(), torch.amp.autocast(device.type, enabled=device.type == "cuda"):
        output_tensor = model(input_tensor, style_tensor)

    # Convert back to numpy
    output = tensor_to_numpy(output_tensor[0])  # (H, W, 3)

    # If we resized, resize output back to original dimensions
    if image_size is not None and (output.shape[:2] != image.shape[:2]):
        output = cv2.resize(
            output, (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_LANCZOS4,
        )

    return output


def main():
    parser = argparse.ArgumentParser(description="Stylize images with trained model.")
    parser.add_argument("--input", type=str, help="Path to single input image.")
    parser.add_argument("--input-dir", type=str, help="Directory of input images.")
    parser.add_argument("--style", required=True, choices=list(STYLE_MAP.keys()))
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", type=str, help="Output path (single image).")
    parser.add_argument("--output-dir", type=str, help="Output directory (batch).")
    parser.add_argument("--image-size", type=int, default=None,
                       help="Resize input to this size. None = keep original.")
    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    if not args.input and not args.input_dir:
        parser.error("Must specify --input or --input-dir")

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Load model
    model = StyleTransferNet.from_config(config)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model = model.to(device)
    model.eval()

    print(f"Model loaded on {device}")
    print(f"Style: {args.style}")

    if args.input:
        # Single image
        image = load_image_cv2(args.input)
        print(f"Input: {args.input} ({image.shape[1]}×{image.shape[0]})")

        t0 = time.time()
        output = predict_single(model, image, args.style, device, args.image_size)
        elapsed = time.time() - t0

        output_path = args.output or f"{args.style}_{os.path.basename(args.input)}"
        save_image_cv2(output, output_path)
        print(f"Output: {output_path} ({elapsed:.2f}s)")

    elif args.input_dir:
        # Batch processing
        output_dir = args.output_dir or f"{args.style}_results"
        os.makedirs(output_dir, exist_ok=True)

        extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        files = sorted([
            f for f in os.listdir(args.input_dir)
            if os.path.splitext(f)[1].lower() in extensions
        ])

        print(f"Processing {len(files)} images...")
        total_time = 0

        for filename in files:
            input_path = os.path.join(args.input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            image = load_image_cv2(input_path)
            t0 = time.time()
            output = predict_single(model, image, args.style, device, args.image_size)
            elapsed = time.time() - t0
            total_time += elapsed

            save_image_cv2(output, output_path)

        avg = total_time / max(1, len(files))
        print(f"Done: {len(files)} images, avg {avg:.2f}s/image")
        print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
