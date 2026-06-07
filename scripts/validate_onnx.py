"""
Validate an exported ONNX model.

Checks model validity, runs inference, and compares against PyTorch output.

Usage:
    python scripts/validate_onnx.py \
        --onnx exports/style_sketch.onnx \
        --checkpoint best.pth \
        --style sketch
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import STYLE_MAP
from models.network import StyleTransferNet
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Validate ONNX model.")
    parser.add_argument("--onnx", required=True, help="ONNX model path.")
    parser.add_argument("--checkpoint", required=True, help="PyTorch checkpoint for comparison.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--style", default="sketch", choices=list(STYLE_MAP.keys()))
    parser.add_argument("--input-height", type=int, default=512)
    parser.add_argument("--input-width", type=int, default=512)
    parser.add_argument("--num-runs", type=int, default=10, help="Benchmark runs.")

    args = parser.parse_args()

    import onnx
    import onnxruntime as ort

    # --- Validate ONNX model structure ---
    print("1. Checking ONNX model validity...")
    model_onnx = onnx.load(args.onnx)
    onnx.checker.check_model(model_onnx)
    print("   ✓ Model is valid")

    # Print model info
    print(f"   IR version: {model_onnx.ir_version}")
    print(f"   Opset version: {model_onnx.opset_import[0].version}")
    file_size = os.path.getsize(args.onnx) / (1024 * 1024)
    print(f"   File size: {file_size:.1f} MB")

    # --- Load PyTorch model ---
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    pytorch_model = StyleTransferNet.from_config(config)
    load_checkpoint(args.checkpoint, pytorch_model, device="cpu")
    pytorch_model.eval()

    # --- Compare outputs ---
    print("\n2. Comparing PyTorch vs ONNX outputs...")
    dummy_image = np.random.randn(1, 3, args.input_height, args.input_width).astype(np.float32)
    style_id = STYLE_MAP[args.style]

    # PyTorch inference
    with torch.no_grad():
        pt_input = torch.from_numpy(dummy_image)
        pt_style = torch.tensor([style_id])
        pt_output = pytorch_model(pt_input, pt_style).numpy()

    # ONNX inference
    session = ort.InferenceSession(args.onnx)
    input_names = [inp.name for inp in session.get_inputs()]

    feed = {"image": dummy_image}
    if "style_id" in input_names:
        feed["style_id"] = np.array([style_id], dtype=np.int64)

    onnx_output = session.run(None, feed)[0]

    # Compare
    max_diff = np.abs(pt_output - onnx_output).max()
    mean_diff = np.abs(pt_output - onnx_output).mean()
    print(f"   Max absolute difference: {max_diff:.2e}")
    print(f"   Mean absolute difference: {mean_diff:.2e}")

    if max_diff < 1e-4:
        print("   ✓ Outputs match within tolerance")
    elif max_diff < 1e-3:
        print("   ⚠ Small differences (likely FP precision)")
    else:
        print("   ✗ Large differences detected!")

    # --- Benchmark ---
    print(f"\n3. Benchmarking ONNX inference ({args.num_runs} runs)...")
    times = []
    for _ in range(args.num_runs):
        t0 = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - t0)

    avg_time = np.mean(times) * 1000
    std_time = np.std(times) * 1000
    print(f"   Average: {avg_time:.1f} ± {std_time:.1f} ms")
    print(f"   Min: {min(times)*1000:.1f} ms, Max: {max(times)*1000:.1f} ms")

    print("\n✓ Validation complete!")


if __name__ == "__main__":
    main()
