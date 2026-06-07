"""
ONNX Runtime inference wrapper.

Drop-in replacement for PyTorch inference, using ONNX Runtime
for deployment scenarios (CPU, NPU).

Usage:
    python -m inference.onnx_inference \
        --input photo.jpg \
        --model exports/sketch.onnx \
        --output sketch_result.jpg
"""

import argparse
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.io import load_image_cv2, save_image_cv2


class ONNXInferenceEngine:
    """
    ONNX Runtime inference wrapper for stylized image generation.

    Args:
        model_path: Path to the .onnx model file.
        providers: ONNX Runtime execution providers.
            Default: ["CPUExecutionProvider"]
    """

    def __init__(
        self,
        model_path: str,
        providers: list = None,
    ):
        import onnxruntime as ort

        if providers is None:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        # Determine if this is a per-style or unified model
        self.is_per_style = len(self.input_names) == 1  # Only "image" input
        self.has_style_input = "style_id" in self.input_names

        # Get expected input shape
        input_shape = self.session.get_inputs()[0].shape
        print(f"ONNX Model loaded: {model_path}")
        print(f"  Inputs: {self.input_names}")
        print(f"  Expected shape: {input_shape}")
        print(f"  Per-style model: {self.is_per_style}")

    def predict(
        self,
        image: np.ndarray,
        style_id: int = 0,
        image_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Run inference on a single image.

        Args:
            image: (H, W, 3) uint8 RGB numpy array.
            style_id: Style index (ignored for per-style models).
            image_size: Resize to this size before inference.

        Returns:
            (H, W, 3) uint8 RGB stylized image.
        """
        orig_h, orig_w = image.shape[:2]

        # Preprocess: resize + normalize to [-1, 1]
        if image_size is not None:
            img = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
        else:
            img = image.copy()

        # HWC uint8 → NCHW float32 [-1, 1]
        input_tensor = img.astype(np.float32)
        input_tensor = input_tensor / 127.5 - 1.0
        input_tensor = np.transpose(input_tensor, (2, 0, 1))  # CHW
        input_tensor = np.expand_dims(input_tensor, 0)  # NCHW

        # Build feed dict
        feed = {"image": input_tensor}
        if self.has_style_input:
            feed["style_id"] = np.array([style_id], dtype=np.int64)

        # Run inference
        outputs = self.session.run(self.output_names, feed)
        output_tensor = outputs[0]  # (1, 3, H, W)

        # Postprocess: NCHW float32 → HWC uint8
        output = output_tensor[0]  # (3, H, W)
        output = np.transpose(output, (1, 2, 0))  # HWC
        output = np.clip((output + 1.0) * 127.5, 0, 255).astype(np.uint8)

        # Resize back to original if needed
        if image_size is not None and (output.shape[0] != orig_h or output.shape[1] != orig_w):
            output = cv2.resize(output, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

        return output


def main():
    parser = argparse.ArgumentParser(description="ONNX Runtime inference.")
    parser.add_argument("--input", required=True, help="Input image path.")
    parser.add_argument("--model", required=True, help="ONNX model path.")
    parser.add_argument("--output", required=True, help="Output image path.")
    parser.add_argument("--style-id", type=int, default=0,
                       help="Style ID (for unified models).")
    parser.add_argument("--image-size", type=int, default=None,
                       help="Resize input (None = keep original).")

    args = parser.parse_args()

    engine = ONNXInferenceEngine(args.model)

    image = load_image_cv2(args.input)
    print(f"Input: {args.input} ({image.shape[1]}×{image.shape[0]})")

    t0 = time.time()
    output = engine.predict(image, style_id=args.style_id, image_size=args.image_size)
    elapsed = time.time() - t0

    save_image_cv2(output, args.output)
    print(f"Output: {args.output} ({elapsed:.3f}s)")


if __name__ == "__main__":
    main()
