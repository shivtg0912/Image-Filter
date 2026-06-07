"""
Multi-Style paired dataset for training and validation.

Loads (input_image, target_image, style_id) triplets where:
    - input_image: Original natural image
    - target_image: Algorithmically generated sketch or watercolor target
    - style_id: 0 for sketch, 1 for watercolor

Each image can appear with either style. During training, styles are
randomly selected to balance the dataset. During validation, both
styles are evaluated for each image.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.transforms import PairedTransform


# Style name to ID mapping
STYLE_MAP = {
    "sketch": 0,
    "watercolor": 1,
}

STYLE_NAMES = {v: k for k, v in STYLE_MAP.items()}


class MultiStyleDataset(Dataset):
    """
    PyTorch Dataset for multi-style image translation training.

    Each sample returns:
        - input_tensor: (3, H, W) float32 in [-1, 1]
        - target_tensor: (3, H, W) float32 in [-1, 1]
        - style_id: int (0=sketch, 1=watercolor)

    Args:
        root: Dataset root directory (e.g., "datasets/coco2017").
        split: Image split directory name (e.g., "train2017" or "val2017").
        style_dirs: Dict mapping style names to their target directories.
            Default: {"sketch": "sketch", "watercolor": "watercolor"}
        image_size: Target image size for transforms.
        crop_pad: Padding for random crop augmentation.
        is_training: If True, apply training augmentations and random style.
        styles: List of style names to include. Default: all styles.
        fixed_style: If set, always use this style (for evaluation).
    """

    def __init__(
        self,
        root: str,
        split: str,
        style_dirs: Optional[Dict[str, str]] = None,
        image_size: int = 256,
        crop_pad: int = 32,
        is_training: bool = True,
        styles: Optional[List[str]] = None,
        fixed_style: Optional[str] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.is_training = is_training
        self.fixed_style = fixed_style

        # Style directories
        if style_dirs is None:
            style_dirs = {"sketch": "sketch", "watercolor": "watercolor"}
        self.style_dirs = style_dirs

        # Active styles
        if styles is not None:
            self.active_styles = [s for s in styles if s in STYLE_MAP]
        else:
            self.active_styles = list(style_dirs.keys())

        if not self.active_styles:
            raise ValueError("No valid styles specified.")

        # Source image directory
        self.source_dir = self.root / split

        if not self.source_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {self.source_dir}")

        # Find valid images (must have targets for all active styles)
        self.image_files = self._discover_valid_images()

        if len(self.image_files) == 0:
            raise RuntimeError(
                f"No valid images found with targets in {self.source_dir}. "
                f"Run target generation first."
            )

        # Transform
        self.transform = PairedTransform(
            image_size=image_size,
            crop_pad=crop_pad,
            is_training=is_training,
        )

    def _discover_valid_images(self) -> List[str]:
        """Find source images that have corresponding targets for all active styles."""
        extensions = {".jpg", ".jpeg", ".png"}

        # Get all source image filenames
        source_files = set()
        for f in os.listdir(self.source_dir):
            if os.path.splitext(f)[1].lower() in extensions:
                source_files.add(f)

        # Filter to those with targets for all active styles
        valid = []
        for filename in sorted(source_files):
            has_all = True
            for style in self.active_styles:
                target_dir = self.root / self.style_dirs[style]
                target_path = target_dir / filename
                if not target_path.is_file():
                    has_all = False
                    break
            if has_all:
                valid.append(filename)

        return valid

    def __len__(self) -> int:
        if self.is_training:
            return len(self.image_files)
        else:
            # During validation with no fixed style, return all combinations
            if self.fixed_style is None:
                return len(self.image_files) * len(self.active_styles)
            return len(self.image_files)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Get a single training/validation sample.

        Returns:
            Tuple of (input_tensor, target_tensor, style_id).
        """
        if self.is_training:
            # Random style selection during training
            filename = self.image_files[index]
            if self.fixed_style:
                style = self.fixed_style
            else:
                style = random.choice(self.active_styles)
        else:
            # Deterministic style selection during validation
            if self.fixed_style:
                filename = self.image_files[index]
                style = self.fixed_style
            else:
                img_idx = index // len(self.active_styles)
                style_idx = index % len(self.active_styles)
                filename = self.image_files[img_idx]
                style = self.active_styles[style_idx]

        style_id = STYLE_MAP[style]

        # Load source image (RGB)
        source_path = str(self.source_dir / filename)
        source_img = cv2.imread(source_path, cv2.IMREAD_COLOR)
        if source_img is None:
            raise IOError(f"Failed to load source: {source_path}")
        source_img = cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB)

        # Load target image (RGB)
        target_dir = self.root / self.style_dirs[style]
        target_path = str(target_dir / filename)
        target_img = cv2.imread(target_path, cv2.IMREAD_COLOR)
        if target_img is None:
            raise IOError(f"Failed to load target: {target_path}")
        target_img = cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB)

        # Apply paired transforms
        input_tensor, target_tensor = self.transform(source_img, target_img)

        return input_tensor, target_tensor, style_id

    def get_style_name(self, style_id: int) -> str:
        """Convert style ID to human-readable name."""
        return STYLE_NAMES.get(style_id, f"unknown_{style_id}")


def create_dataloaders(config: dict) -> Tuple:
    """
    Create training and validation DataLoaders from config.

    Args:
        config: Full configuration dictionary.

    Returns:
        (train_loader, val_loader) tuple.
    """
    data_cfg = config["data"]

    train_dataset = MultiStyleDataset(
        root=data_cfg["root"],
        split=data_cfg["train_dir"],
        image_size=data_cfg["image_size"],
        crop_pad=data_cfg.get("crop_pad", 32),
        is_training=True,
    )

    val_dataset = MultiStyleDataset(
        root=data_cfg["root"],
        split=data_cfg["val_dir"],
        image_size=data_cfg["image_size"],
        crop_pad=0,
        is_training=False,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=data_cfg.get("pin_memory", True),
        drop_last=True,
        persistent_workers=data_cfg.get("num_workers", 4) > 0,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=data_cfg.get("pin_memory", True),
        drop_last=False,
    )

    return train_loader, val_loader
