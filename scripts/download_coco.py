"""
Download COCO 2017 dataset images.

Downloads train2017 and val2017 image splits from the official COCO mirrors.
Extracts them into the specified dataset directory.

Usage:
    python scripts/download_coco.py --output ./datasets/coco2017
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

# COCO 2017 download URLs
COCO_URLS = {
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
}


def download_file(url: str, destination: str) -> None:
    """
    Download a file with progress display.

    Args:
        url: URL to download.
        destination: Local file path to save.
    """
    import urllib.request

    print(f"Downloading: {url}")
    print(f"Destination: {destination}")

    os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100.0, downloaded * 100.0 / total_size)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            sys.stdout.write(
                f"\r  Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)"
            )
            sys.stdout.flush()

    urllib.request.urlretrieve(url, destination, reporthook=_progress)
    print()  # newline after progress


def extract_zip(zip_path: str, extract_to: str) -> None:
    """
    Extract a zip file.

    Args:
        zip_path: Path to the zip file.
        extract_to: Directory to extract into.
    """
    print(f"Extracting: {zip_path} → {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print(f"  Done. Extracted to: {extract_to}")


def main():
    parser = argparse.ArgumentParser(
        description="Download COCO 2017 dataset images."
    )
    parser.add_argument(
        "--output", type=str, default="./datasets/coco2017",
        help="Output directory for COCO images."
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train2017", "val2017"],
        choices=["train2017", "val2017"],
        help="Which splits to download."
    )
    parser.add_argument(
        "--keep-zip", action="store_true",
        help="Keep the downloaded zip files after extraction."
    )

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        split_dir = output_dir / split
        if split_dir.is_dir() and len(list(split_dir.glob("*.jpg"))) > 100:
            print(f"Split '{split}' already exists with images. Skipping download.")
            continue

        url = COCO_URLS[split]
        zip_path = str(output_dir / f"{split}.zip")

        # Download
        if not os.path.isfile(zip_path):
            download_file(url, zip_path)
        else:
            print(f"Zip already exists: {zip_path}")

        # Extract
        extract_zip(zip_path, str(output_dir))

        # Cleanup zip
        if not args.keep_zip and os.path.isfile(zip_path):
            os.remove(zip_path)
            print(f"  Removed: {zip_path}")

    print(f"\nCOCO 2017 dataset ready at: {output_dir}")

    # Print stats
    for split in args.splits:
        split_dir = output_dir / split
        if split_dir.is_dir():
            count = len(list(split_dir.glob("*.jpg")))
            print(f"  {split}: {count} images")


if __name__ == "__main__":
    main()
