"""
Generate all artistic targets from downloaded COCO images.

Convenience wrapper around the target generation pipeline.

Usage:
    python scripts/generate_all_targets.py --config configs/default.yaml
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from data.target_generation.generate_targets import generate_targets


def main():
    parser = argparse.ArgumentParser(
        description="Generate sketch and watercolor targets for all dataset images."
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to config file."
    )
    parser.add_argument(
        "--split", type=str, default="both",
        choices=["train", "val", "both"],
        help="Which split to process."
    )
    parser.add_argument(
        "--styles", nargs="+", default=["sketch", "watercolor"],
        help="Styles to generate."
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Override number of workers."
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Limit number of images per split."
    )

    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    root = data_cfg["root"]
    workers = args.workers or data_cfg.get("num_workers", 4)

    splits = []
    if args.split in ("train", "both"):
        splits.append(data_cfg["train_dir"])
    if args.split in ("val", "both"):
        splits.append(data_cfg["val_dir"])

    for split_name in splits:
        source_dir = os.path.join(root, split_name)

        if not os.path.isdir(source_dir):
            print(f"Source directory not found: {source_dir}")
            print("Run 'python scripts/download_coco.py' first.")
            continue

        print(f"\n{'='*60}")
        print(f"Processing split: {split_name}")
        print(f"{'='*60}")

        # Output targets alongside the source split directory
        generate_targets(
            source_dir=source_dir,
            output_root=root,
            styles=args.styles,
            num_workers=workers,
            limit=args.limit,
        )

    print("\nAll target generation complete!")


if __name__ == "__main__":
    main()
