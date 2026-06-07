"""
Colored Pencil Sketch target generator.

Produces a colored pencil sketch effect that preserves color information
while adding sketch-like qualities: visible edges, hatching texture, and
a hand-drawn look with reduced detail.

Pipeline:
    1. Grayscale → invert → Gaussian blur → color dodge blend → base sketch
    2. Edge extraction via Canny → edge overlay for sharp lines
    3. CLAHE contrast enhancement on the sketch base
    4. Color blending: mix original colors with sketch luminance
    5. Detail reduction via bilateral filter for pencil-stroke smoothing
    6. Final contrast and saturation tuning

The output is a 3-channel RGB colored sketch image.
"""

import cv2
import numpy as np

from data.target_generation.base import BaseTargetGenerator


class SketchGenerator(BaseTargetGenerator):
    """
    Generate colored pencil sketch targets from natural images.

    Args:
        blur_ksize: Gaussian blur kernel size for dodge blend (odd number).
        color_strength: How much original color to blend in [0.0, 1.0].
            0.0 = pure grayscale sketch, 1.0 = fully colored.
        edge_strength: Strength of edge overlay [0.0, 1.0].
        clahe_clip: CLAHE clip limit for contrast enhancement.
        bilateral_d: Bilateral filter diameter for smoothing.
        bilateral_sigma_color: Bilateral filter sigma in color space.
        bilateral_sigma_space: Bilateral filter sigma in coordinate space.
    """

    def __init__(
        self,
        blur_ksize: int = 21,
        color_strength: float = 0.4,
        edge_strength: float = 0.15,
        clahe_clip: float = 2.0,
        bilateral_d: int = 7,
        bilateral_sigma_color: float = 50.0,
        bilateral_sigma_space: float = 50.0,
    ):
        self.blur_ksize = blur_ksize
        self.color_strength = color_strength
        self.edge_strength = edge_strength
        self.clahe_clip = clahe_clip
        self.bilateral_d = bilateral_d
        self.bilateral_sigma_color = bilateral_sigma_color
        self.bilateral_sigma_space = bilateral_sigma_space

    def generate(self, image: np.ndarray) -> np.ndarray:
        """
        Generate a colored pencil sketch from an RGB image.

        Args:
            image: (H, W, 3) uint8 RGB image.

        Returns:
            (H, W, 3) uint8 RGB colored sketch image.
        """
        self.validate_input(image)

        # Work in BGR for OpenCV operations
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # --- Step 1: Base pencil sketch (grayscale) ---
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)
        blurred = cv2.GaussianBlur(
            inverted, (self.blur_ksize, self.blur_ksize), sigmaX=0
        )
        # Color dodge blend: result = gray / (255 - blurred) * 256
        sketch_base = cv2.divide(gray, 255 - blurred, scale=256.0)

        # --- Step 2: CLAHE contrast enhancement ---
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip, tileGridSize=(8, 8)
        )
        sketch_enhanced = clahe.apply(sketch_base)

        # --- Step 3: Edge overlay for sharp lines ---
        edges = cv2.Canny(gray, threshold1=30, threshold2=100)
        # Dilate edges slightly for visibility
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        # Invert: edges become dark lines on white background
        edges_inv = cv2.bitwise_not(edges)

        # Blend edges with sketch
        sketch_with_edges = cv2.multiply(
            sketch_enhanced.astype(np.float32) / 255.0,
            edges_inv.astype(np.float32) / 255.0,
        )
        sketch_with_edges = (
            sketch_with_edges * (1.0 - self.edge_strength)
            + (edges_inv.astype(np.float32) / 255.0) * self.edge_strength
        )
        sketch_gray = np.clip(sketch_with_edges * 255, 0, 255).astype(np.uint8)

        # --- Step 4: Color blending ---
        # Smooth the original to reduce noise before color extraction
        color_smooth = cv2.bilateralFilter(
            bgr,
            self.bilateral_d,
            self.bilateral_sigma_color,
            self.bilateral_sigma_space,
        )

        # Convert sketch to 3-channel
        sketch_bgr = cv2.cvtColor(sketch_gray, cv2.COLOR_GRAY2BGR)

        # Blend: colored sketch = sketch_luminance × color_info
        # Use LAB space for clean luminance/color separation
        lab_color = cv2.cvtColor(color_smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_sketch = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Replace luminance channel with sketch, keep a/b color channels
        blended_lab = lab_sketch.copy()
        blended_lab[:, :, 1] = (
            lab_sketch[:, :, 1] * (1.0 - self.color_strength)
            + lab_color[:, :, 1] * self.color_strength
        )
        blended_lab[:, :, 2] = (
            lab_sketch[:, :, 2] * (1.0 - self.color_strength)
            + lab_color[:, :, 2] * self.color_strength
        )

        blended_lab = np.clip(blended_lab, 0, 255).astype(np.uint8)
        colored_sketch = cv2.cvtColor(blended_lab, cv2.COLOR_LAB2BGR)

        # --- Step 5: Final smoothing for pencil-stroke texture ---
        colored_sketch = cv2.bilateralFilter(colored_sketch, 5, 40, 40)

        # Convert back to RGB
        result = cv2.cvtColor(colored_sketch, cv2.COLOR_BGR2RGB)

        return result
