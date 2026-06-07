"""
Image I/O utilities.

Handles loading, saving, normalization, and file discovery for the pipeline.
All images are processed as RGB internally. Model operates in [-1, 1] range.
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image


# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def discover_images(directory: str, extensions: Optional[set] = None) -> List[str]:
    """
    Recursively discover all image files in a directory.

    Args:
        directory: Root directory to search.
        extensions: Set of valid extensions. Defaults to IMAGE_EXTENSIONS.

    Returns:
        Sorted list of absolute image file paths.
    """
    if extensions is None:
        extensions = IMAGE_EXTENSIONS

    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    image_paths = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            image_paths.append(str(path))

    return image_paths


def load_image_cv2(path: str, color: bool = True) -> np.ndarray:
    """
    Load an image using OpenCV, returned as RGB uint8 numpy array.

    Args:
        path: Path to the image file.
        color: If True, load as 3-channel RGB. If False, load as grayscale.

    Returns:
        numpy array of shape (H, W, 3) for color or (H, W) for grayscale, dtype uint8.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")

    flags = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(path, flags)

    if img is None:
        raise IOError(f"Failed to load image: {path}")

    if color:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


def save_image_cv2(image: np.ndarray, path: str) -> None:
    """
    Save a numpy image (RGB uint8) to disk.

    Args:
        image: numpy array, shape (H, W, 3) RGB or (H, W) grayscale, dtype uint8.
        path: Output file path.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    cv2.imwrite(path, image)


def numpy_to_tensor(image: np.ndarray) -> torch.Tensor:
    """
    Convert a uint8 numpy image to a normalized float32 tensor in [-1, 1].

    Args:
        image: (H, W, 3) uint8 numpy array.

    Returns:
        (3, H, W) float32 tensor in [-1, 1].
    """
    # HWC -> CHW, uint8 -> float32, [0,255] -> [-1,1]
    tensor = torch.from_numpy(image).permute(2, 0, 1).float()
    tensor = tensor / 127.5 - 1.0
    return tensor


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a [-1, 1] float tensor to uint8 numpy image.

    Args:
        tensor: (3, H, W) or (B, 3, H, W) float tensor in [-1, 1].

    Returns:
        (H, W, 3) uint8 numpy array (single image) or
        (B, H, W, 3) for batched input.
    """
    if tensor.dim() == 4:
        # Batched: (B, C, H, W) -> (B, H, W, C)
        arr = tensor.detach().cpu().clamp(-1, 1)
        arr = ((arr + 1.0) * 127.5).byte().permute(0, 2, 3, 1).numpy()
    else:
        # Single: (C, H, W) -> (H, W, C)
        arr = tensor.detach().cpu().clamp(-1, 1)
        arr = ((arr + 1.0) * 127.5).byte().permute(1, 2, 0).numpy()

    return arr


def resize_image(
    image: np.ndarray,
    size: Union[int, Tuple[int, int]],
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """
    Resize an image to the given size.

    Args:
        image: Input image as numpy array.
        size: Target size as (width, height) or single int for square.
        interpolation: OpenCV interpolation method.

    Returns:
        Resized image.
    """
    if isinstance(size, int):
        size = (size, size)

    return cv2.resize(image, size, interpolation=interpolation)


def make_grid(
    images: List[np.ndarray],
    nrow: int = 4,
    padding: int = 4,
    pad_value: int = 255,
) -> np.ndarray:
    """
    Arrange a list of images into a grid.

    Args:
        images: List of (H, W, 3) uint8 numpy arrays (same size).
        nrow: Number of images per row.
        padding: Padding between images in pixels.
        pad_value: Padding color (0=black, 255=white).

    Returns:
        Grid image as (grid_H, grid_W, 3) uint8 numpy array.
    """
    if not images:
        raise ValueError("No images provided for grid.")

    n = len(images)
    h, w = images[0].shape[:2]
    ncol = nrow
    nrow_actual = (n + ncol - 1) // ncol

    grid_h = nrow_actual * h + (nrow_actual + 1) * padding
    grid_w = ncol * w + (ncol + 1) * padding

    grid = np.full((grid_h, grid_w, 3), pad_value, dtype=np.uint8)

    for idx, img in enumerate(images):
        row = idx // ncol
        col = idx % ncol
        y = padding + row * (h + padding)
        x = padding + col * (w + padding)
        grid[y : y + h, x : x + w] = img

    return grid
