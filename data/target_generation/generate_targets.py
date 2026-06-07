"""
Batch target generation CLI.

Processes a directory of source images and generates sketch and watercolor
targets in parallel using multiprocessing.

Usage:
    python -m data.target_generation.generate_targets \
        --source datasets/coco2017/train2017 \
        --output datasets/coco2017 \
        --styles sketch watercolor \
        --workers 8
"""

import argparse
import os
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from data.target_generation.sketch import SketchGenerator
from data.target_generation.watercolor import WatercolorGenerator


# Global generators (initialized per-worker)
_sketch_gen = None
_watercolor_gen = None


def _init_worker():
    """Initialize generators in each worker process."""
    global _sketch_gen, _watercolor_gen
    _sketch_gen = SketchGenerator()
    _watercolor_gen = WatercolorGenerator()


def _process_single(args: Tuple[str, str, List[str]]) -> Tuple[str, bool, str]:
    """
    Process a single image: generate target(s) for specified styles.

    Args:
        args: (source_path, output_root, styles_list)

    Returns:
        (filename, success, error_message)
    """
    source_path, output_root, styles = args
    filename = os.path.basename(source_path)

    try:
        # Load source image
        img_bgr = cv2.imread(source_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return (filename, False, "Failed to load image")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        for style in styles:
            output_dir = os.path.join(output_root, style)
            output_path = os.path.join(output_dir, filename)

            # Skip if already generated
            if os.path.isfile(output_path):
                continue

            if style == "sketch":
                target = _sketch_gen.generate(img_rgb)
            elif style == "watercolor":
                target = _watercolor_gen.generate(img_rgb)
            else:
                return (filename, False, f"Unknown style: {style}")

            # Save as BGR
            target_bgr = cv2.cvtColor(target, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, target_bgr)

        return (filename, True, "")

    except Exception as e:
        return (filename, False, str(e))


def generate_targets(
    source_dir: str,
    output_root: str,
    styles: List[str],
    num_workers: int = 4,
    limit: int = 0,
) -> None:
    """
    Generate artistic targets for all images in a directory.

    Args:
        source_dir: Directory containing source images.
        output_root: Root directory for output (style subdirs will be created).
        styles: List of styles to generate ("sketch", "watercolor").
        num_workers: Number of parallel workers.
        limit: Max images to process (0 = all).
    """
    # Discover source images
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    source_files = sorted([
        os.path.join(source_dir, f)
        for f in os.listdir(source_dir)
        if os.path.splitext(f)[1].lower() in extensions
    ])

    if limit > 0:
        source_files = source_files[:limit]

    if not source_files:
        print(f"No images found in {source_dir}")
        return

    print(f"Found {len(source_files)} source images")
    print(f"Generating targets for styles: {styles}")
    print(f"Output root: {output_root}")

    # Create output directories
    for style in styles:
        os.makedirs(os.path.join(output_root, style), exist_ok=True)

    # Prepare worker arguments
    work_items = [(path, output_root, styles) for path in source_files]

    # Process with multiprocessing pool
    success_count = 0
    fail_count = 0

    with Pool(num_workers, initializer=_init_worker) as pool:
        results = pool.imap_unordered(_process_single, work_items, chunksize=4)

        with tqdm(total=len(work_items), desc="Generating targets") as pbar:
            for filename, success, error in results:
                if success:
                    success_count += 1
                else:
                    fail_count += 1
                    if error:
                        tqdm.write(f"  FAIL: {filename} — {error}")
                pbar.update(1)

    print(f"\nDone: {success_count} succeeded, {fail_count} failed")


def main():
    parser = argparse.ArgumentParser(
        description="Generate sketch and watercolor targets from source images."
    )
    parser.add_argument(
        "--source", required=True,
        help="Directory containing source images."
    )
    parser.add_argument(
        "--output", required=True,
        help="Output root directory (style subdirs will be created)."
    )
    parser.add_argument(
        "--styles", nargs="+", default=["sketch", "watercolor"],
        choices=["sketch", "watercolor"],
        help="Styles to generate."
    )
    parser.add_argument(
        "--workers", type=int, default=min(8, cpu_count()),
        help="Number of parallel workers."
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Max images to process (0 = all)."
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Run quick verification on generated targets."
    )

    args = parser.parse_args()

    generate_targets(
        source_dir=args.source,
        output_root=args.output,
        styles=args.styles,
        num_workers=args.workers,
        limit=args.limit,
    )

    if args.verify:
        print("\nVerifying generated targets...")
        for style in args.styles:
            style_dir = os.path.join(args.output, style)
            if os.path.isdir(style_dir):
                count = len([
                    f for f in os.listdir(style_dir)
                    if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png"}
                ])
                print(f"  {style}: {count} images generated")
            else:
                print(f"  {style}: directory not found!")


if __name__ == "__main__":
    main()
