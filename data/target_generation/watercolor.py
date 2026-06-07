"""
Watercolor style target generator.

Produces a watercolor painting effect with smooth color regions, limited
palette, preserved edges, and vibrant colors typical of watercolor art.

Pipeline:
    1. Repeated bilateral filtering for paint-like smooth regions
    2. Color quantization via K-means clustering for limited palette
    3. Edge extraction and overlay for structure preservation
    4. OpenCV stylization for paint-stroke texture
    5. Saturation boost for vibrant watercolor feel
    6. Final Gaussian blur for wet-edge softening

The output is a 3-channel RGB watercolor-style image.
"""

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from data.target_generation.base import BaseTargetGenerator


class WatercolorGenerator(BaseTargetGenerator):
    """
    Generate watercolor-style targets from natural images.

    Args:
        bilateral_iterations: Number of bilateral filter passes.
        bilateral_d: Bilateral filter diameter.
        bilateral_sigma_color: Bilateral sigma in color space.
        bilateral_sigma_space: Bilateral sigma in coordinate space.
        num_colors: Number of colors for K-means quantization.
        stylization_sigma_s: Spatial sigma for cv2.stylization().
        stylization_sigma_r: Range sigma for cv2.stylization().
        saturation_boost: Saturation multiplier (1.0 = no change).
        edge_opacity: Edge overlay opacity [0.0, 1.0].
        final_blur_ksize: Final Gaussian blur kernel size (0 = disabled).
    """

    def __init__(
        self,
        bilateral_iterations: int = 3,
        bilateral_d: int = 9,
        bilateral_sigma_color: float = 75.0,
        bilateral_sigma_space: float = 75.0,
        num_colors: int = 24,
        stylization_sigma_s: float = 60.0,
        stylization_sigma_r: float = 0.45,
        saturation_boost: float = 1.25,
        edge_opacity: float = 0.15,
        final_blur_ksize: int = 3,
    ):
        self.bilateral_iterations = bilateral_iterations
        self.bilateral_d = bilateral_d
        self.bilateral_sigma_color = bilateral_sigma_color
        self.bilateral_sigma_space = bilateral_sigma_space
        self.num_colors = num_colors
        self.stylization_sigma_s = stylization_sigma_s
        self.stylization_sigma_r = stylization_sigma_r
        self.saturation_boost = saturation_boost
        self.edge_opacity = edge_opacity
        self.final_blur_ksize = final_blur_ksize

    def generate(self, image: np.ndarray) -> np.ndarray:
        """
        Generate a watercolor-style image from an RGB input.

        Args:
            image: (H, W, 3) uint8 RGB image.

        Returns:
            (H, W, 3) uint8 RGB watercolor image.
        """
        self.validate_input(image)

        # Work in BGR for OpenCV
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # --- Step 1: Repeated bilateral filtering for smooth paint regions ---
        smoothed = bgr.copy()
        for _ in range(self.bilateral_iterations):
            smoothed = cv2.bilateralFilter(
                smoothed,
                self.bilateral_d,
                self.bilateral_sigma_color,
                self.bilateral_sigma_space,
            )

        # --- Step 2: Color quantization via K-means ---
        quantized = self._quantize_colors(smoothed, self.num_colors)

        # --- Step 3: Edge extraction for structure ---
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            blockSize=9,
            C=2,
        )
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        # Combine quantized image with edges
        combined = cv2.bitwise_and(quantized, edges_bgr)

        # --- Step 4: Stylization for paint-stroke effect ---
        stylized = cv2.stylization(
            combined,
            sigma_s=self.stylization_sigma_s,
            sigma_r=self.stylization_sigma_r,
        )

        # --- Step 5: Saturation boost for vibrant colors ---
        hsv = cv2.cvtColor(stylized, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1] * self.saturation_boost, 0, 255
        )
        boosted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # --- Step 6: Subtle edge overlay for definition ---
        # Softer edges for watercolor feel
        soft_edges = cv2.GaussianBlur(edges, (3, 3), 0)
        soft_edges_bgr = cv2.cvtColor(soft_edges, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0

        result = boosted.astype(np.float32)
        result = result * (1.0 - self.edge_opacity) + result * soft_edges_bgr * self.edge_opacity
        result = np.clip(result, 0, 255).astype(np.uint8)

        # --- Step 7: Final soft blur for wet-edge look ---
        if self.final_blur_ksize > 0:
            result = cv2.GaussianBlur(
                result,
                (self.final_blur_ksize, self.final_blur_ksize),
                sigmaX=0,
            )

        # Convert back to RGB
        return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _quantize_colors(image: np.ndarray, n_colors: int) -> np.ndarray:
        """
        Reduce the color palette using Mini-Batch K-Means clustering.

        Args:
            image: BGR uint8 image.
            n_colors: Number of target colors.

        Returns:
            Color-quantized BGR uint8 image.
        """
        h, w, c = image.shape
        pixels = image.reshape(-1, 3).astype(np.float32)

        # Mini-Batch KMeans for speed on large images
        kmeans = MiniBatchKMeans(
            n_clusters=n_colors,
            batch_size=1024,
            n_init=3,
            max_iter=100,
            random_state=42,
        )
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_.astype(np.uint8)

        quantized = centers[labels].reshape(h, w, c)
        return quantized
