"""
ONNX export and validation utilities.

Supports two export modes:
    1. Per-style export: Bakes style_id as a constant for optimal NPU performance.
    2. Unified export: Keeps style_id as a dynamic input for flexibility.

Usage:
    python scripts/export_onnx.py --checkpoint best.pth --mode per-style
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from models.network import StyleTransferNet


class ONNXExportWrapper(torch.nn.Module):
    """
    Wrapper for ONNX export with a baked-in style ID.

    Used for per-style export mode where the style is fixed
    at export time for optimal NPU inference.

    Args:
        model: StyleTransferNet model.
        style_id: Fixed style ID to bake into the model.
    """

    def __init__(self, model: StyleTransferNet, style_id: int):
        super().__init__()
        self.model = model
        self.register_buffer(
            "style_id_tensor",
            torch.tensor([style_id], dtype=torch.long),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Forward with fixed style ID.

        Args:
            image: (1, 3, H, W) input image.

        Returns:
            (1, 3, H, W) stylized output.
        """
        batch_size = image.shape[0]
        style_ids = self.style_id_tensor.expand(batch_size)
        return self.model(image, style_ids)


def export_to_onnx(
    model: StyleTransferNet,
    output_path: str,
    style_id: Optional[int] = None,
    input_size: Tuple[int, ...] = (1, 3, 512, 512),
    opset_version: int = 17,
    validate: bool = True,
    dynamic_axes: bool = False,
) -> str:
    """
    Export StyleTransferNet to ONNX format.

    Args:
        model: Trained StyleTransferNet.
        output_path: Path for the exported .onnx file.
        style_id: If provided, bake this style_id (per-style export).
            If None, export with style_id as dynamic input (unified export).
        input_size: Input tensor shape for tracing.
        opset_version: ONNX opset version.
        validate: If True, validate exported model against PyTorch output.
        dynamic_axes: If True, allow dynamic batch size.

    Returns:
        Path to the exported ONNX file.
    """
    model.eval()
    model = model.cpu()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Dummy input
    dummy_image = torch.randn(*input_size)

    if style_id is not None:
        # Per-style export: wrap model with fixed style_id
        export_model = ONNXExportWrapper(model, style_id)
        export_model.eval()

        input_names = ["image"]
        output_names = ["stylized_image"]

        dyn_axes = {"image": {0: "batch"}, "stylized_image": {0: "batch"}} if dynamic_axes else None

        torch.onnx.export(
            export_model,
            (dummy_image,),
            output_path,
            input_names=input_names,
            output_names=output_names,
            opset_version=opset_version,
            dynamic_axes=dyn_axes,
            do_constant_folding=True,
        )

        # Validate
        if validate:
            with torch.no_grad():
                expected = export_model(dummy_image).numpy()
            _validate_onnx(output_path, {"image": dummy_image.numpy()}, expected)

    else:
        # Unified export: style_id as input
        dummy_style = torch.tensor([0], dtype=torch.long)

        input_names = ["image", "style_id"]
        output_names = ["stylized_image"]

        dyn_axes = {
            "image": {0: "batch"},
            "style_id": {0: "batch"},
            "stylized_image": {0: "batch"},
        } if dynamic_axes else None

        torch.onnx.export(
            model,
            (dummy_image, dummy_style),
            output_path,
            input_names=input_names,
            output_names=output_names,
            opset_version=opset_version,
            dynamic_axes=dyn_axes,
            do_constant_folding=True,
        )

        # Validate
        if validate:
            with torch.no_grad():
                expected = model(dummy_image, dummy_style).numpy()
            _validate_onnx(
                output_path,
                {"image": dummy_image.numpy(), "style_id": dummy_style.numpy()},
                expected,
            )

    # Print model size
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Exported ONNX model: {output_path} ({file_size:.1f} MB)")

    return output_path


def _validate_onnx(
    onnx_path: str,
    inputs: dict,
    expected_output: np.ndarray,
    tolerance: float = 1e-4,
) -> None:
    """
    Validate ONNX model output against PyTorch output.

    Args:
        onnx_path: Path to ONNX model.
        inputs: Dict of input_name -> numpy array.
        expected_output: Expected PyTorch output as numpy array.
        tolerance: Maximum allowed absolute difference.
    """
    import onnx
    import onnxruntime as ort

    # Check model validity
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("  ✓ ONNX model is valid")

    # Run ONNX inference
    session = ort.InferenceSession(onnx_path)
    onnx_output = session.run(None, inputs)[0]

    # Compare
    max_diff = np.abs(expected_output - onnx_output).max()
    mean_diff = np.abs(expected_output - onnx_output).mean()

    if max_diff < tolerance:
        print(f"  ✓ Validation passed (max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e})")
    else:
        print(f"  ⚠ Validation warning: max_diff={max_diff:.2e} > tolerance={tolerance:.2e}")
        print(f"    mean_diff={mean_diff:.2e}")
