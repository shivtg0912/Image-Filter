"""
Abstract base class for algorithmic target generators.

Each style generator transforms a natural RGB image into its
corresponding artistic target using classical image processing only.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseTargetGenerator(ABC):
    """
    Base class for all target image generators.

    Subclasses must implement the `generate` method which takes an RGB
    image and returns the stylized target as an RGB image.
    """

    @abstractmethod
    def generate(self, image: np.ndarray) -> np.ndarray:
        """
        Generate the stylized target image.

        Args:
            image: Input image as (H, W, 3) uint8 RGB numpy array.

        Returns:
            Stylized target as (H, W, 3) uint8 RGB numpy array.
        """
        raise NotImplementedError

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Callable interface for the generator."""
        return self.generate(image)

    @staticmethod
    def validate_input(image: np.ndarray) -> None:
        """Validate that the input is a valid RGB image."""
        if image is None:
            raise ValueError("Input image is None.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"Expected (H, W, 3) RGB image, got shape {image.shape}"
            )
        if image.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got dtype {image.dtype}")
