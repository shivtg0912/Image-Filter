"""
Paired image transforms for training and validation.

Key design: spatial transforms (crop, flip) are applied identically to both
input and target images. Color augmentations are applied only to the input.
"""

import random
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


class PairedTransform:
    """
    Apply identical spatial transforms to input and target images.
    Color jitter is applied only to the input image.

    Args:
        image_size: Target output size (H=W).
        crop_pad: Pixels to pad before random crop (training augmentation).
        is_training: If True, apply random augmentations. If False, center crop only.
        color_jitter: If True, apply mild color jitter to input (training only).
    """

    def __init__(
        self,
        image_size: int = 256,
        crop_pad: int = 32,
        is_training: bool = True,
        color_jitter: bool = True,
    ):
        self.image_size = image_size
        self.crop_pad = crop_pad
        self.is_training = is_training
        self.color_jitter = color_jitter and is_training

    def __call__(
        self,
        input_img: np.ndarray,
        target_img: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Transform a pair of images.

        Args:
            input_img: (H, W, 3) uint8 RGB input image.
            target_img: (H, W, 3) uint8 RGB target image.

        Returns:
            Tuple of (input_tensor, target_tensor), each (3, H, W) in [-1, 1].
        """
        # --- Step 1: Resize both to a common size ---
        if self.is_training:
            resize_to = self.image_size + self.crop_pad
        else:
            resize_to = self.image_size

        input_img = cv2.resize(input_img, (resize_to, resize_to), interpolation=cv2.INTER_AREA)
        target_img = cv2.resize(target_img, (resize_to, resize_to), interpolation=cv2.INTER_AREA)

        # --- Step 2: Random crop (training) or center crop (validation) ---
        if self.is_training and resize_to > self.image_size:
            top = random.randint(0, resize_to - self.image_size)
            left = random.randint(0, resize_to - self.image_size)
        else:
            top = (resize_to - self.image_size) // 2
            left = (resize_to - self.image_size) // 2

        input_img = input_img[top : top + self.image_size, left : left + self.image_size]
        target_img = target_img[top : top + self.image_size, left : left + self.image_size]

        # --- Step 3: Random horizontal flip ---
        if self.is_training and random.random() > 0.5:
            input_img = np.fliplr(input_img).copy()
            target_img = np.fliplr(target_img).copy()

        # --- Step 4: Color jitter (input only) ---
        if self.color_jitter:
            input_img = self._apply_color_jitter(input_img)

        # --- Step 5: Convert to tensors in [-1, 1] ---
        input_tensor = self._to_tensor(input_img)
        target_tensor = self._to_tensor(target_img)

        return input_tensor, target_tensor

    def _apply_color_jitter(self, image: np.ndarray) -> np.ndarray:
        """Apply mild color jitter to diversify input appearance."""
        img = image.astype(np.float32)

        # Brightness: ±10%
        if random.random() > 0.5:
            factor = 1.0 + random.uniform(-0.1, 0.1)
            img = img * factor

        # Contrast: ±10%
        if random.random() > 0.5:
            factor = 1.0 + random.uniform(-0.1, 0.1)
            mean = img.mean()
            img = (img - mean) * factor + mean

        # Saturation: ±15%
        if random.random() > 0.5:
            hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            factor = 1.0 + random.uniform(-0.15, 0.15)
            hsv[:, :, 1] = hsv[:, :, 1] * factor
            hsv = np.clip(hsv, 0, 255).astype(np.uint8)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)

        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def _to_tensor(image: np.ndarray) -> torch.Tensor:
        """Convert HWC uint8 numpy to CHW float32 tensor in [-1, 1]."""
        tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        tensor = tensor / 127.5 - 1.0
        return tensor


class InferenceTransform:
    """
    Transform for inference: resize + normalize, no augmentation.

    Args:
        image_size: Target size (H=W). If None, keep original resolution.
    """

    def __init__(self, image_size: Optional[int] = None):
        self.image_size = image_size

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """
        Transform a single image for inference.

        Args:
            image: (H, W, 3) uint8 RGB numpy array.

        Returns:
            (1, 3, H, W) float32 tensor in [-1, 1].
        """
        if self.image_size is not None:
            image = cv2.resize(
                image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
            )

        tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        tensor = tensor / 127.5 - 1.0
        return tensor.unsqueeze(0)  # Add batch dimension
