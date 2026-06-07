"""
Visualization tools for generating comparison grids.

Creates side-by-side comparison images:
    [Input | Sketch Target | Sketch Output | Watercolor Target | Watercolor Output]

Usage:
    python -m evaluation.visualize \
        --checkpoint experiments/multi_style_v1/checkpoints/best.pth \
        --config configs/default.yaml \
        --num-samples 16 \
        --output visualizations/
"""

import argparse
import os
import sys

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import MultiStyleDataset, STYLE_MAP
from models.network import StyleTransferNet
from utils.checkpoint import load_checkpoint
from utils.io import tensor_to_numpy, make_grid, save_image_cv2


def generate_comparison_grid(
    model: StyleTransferNet,
    dataset: MultiStyleDataset,
    device: torch.device,
    num_samples: int = 8,
    output_path: str = "comparison.png",
) -> None:
    """
    Generate a comparison grid image.

    Layout per row: Input | Sketch Target | Sketch Output | WC Target | WC Output

    Args:
        model: Trained StyleTransferNet.
        dataset: Validation dataset.
        device: Torch device.
        num_samples: Number of images to visualize.
        output_path: Path to save the grid image.
    """
    model.eval()
    rows = []

    for i in range(min(num_samples, len(dataset.image_files))):
        # Load source image
        filename = dataset.image_files[i]
        source_path = str(dataset.source_dir / filename)
        source_img = cv2.imread(source_path, cv2.IMREAD_COLOR)
        source_img = cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB)
        source_img = cv2.resize(source_img, (256, 256))

        row_images = [source_img]

        for style_name, style_id in STYLE_MAP.items():
            # Load target
            target_dir = dataset.root / dataset.style_dirs.get(style_name, style_name)
            target_path = str(target_dir / filename)
            if os.path.isfile(target_path):
                target_img = cv2.imread(target_path, cv2.IMREAD_COLOR)
                target_img = cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB)
                target_img = cv2.resize(target_img, (256, 256))
            else:
                target_img = np.zeros((256, 256, 3), dtype=np.uint8)

            # Generate model output
            input_tensor = torch.from_numpy(source_img).permute(2, 0, 1).float() / 127.5 - 1.0
            input_tensor = input_tensor.unsqueeze(0).to(device)
            style_tensor = torch.tensor([style_id], device=device)

            with torch.no_grad(), torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                output_tensor = model(input_tensor, style_tensor)

            output_img = tensor_to_numpy(output_tensor[0])

            row_images.extend([target_img, output_img])

        rows.append(row_images)

    # Flatten into a single list for grid layout
    # Each row has 5 images: input, sketch_target, sketch_out, wc_target, wc_out
    all_images = []
    for row in rows:
        all_images.extend(row)

    grid = make_grid(all_images, nrow=5, padding=4, pad_value=255)
    save_image_cv2(grid, output_path)
    print(f"Comparison grid saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate visual comparisons.")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--output", default="visualizations/comparison.png")
    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model = StyleTransferNet.from_config(config)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model = model.to(device)

    data_cfg = config["data"]
    dataset = MultiStyleDataset(
        root=data_cfg["root"],
        split=data_cfg["val_dir"],
        image_size=data_cfg["image_size"],
        is_training=False,
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    generate_comparison_grid(model, dataset, device, args.num_samples, args.output)


if __name__ == "__main__":
    main()
