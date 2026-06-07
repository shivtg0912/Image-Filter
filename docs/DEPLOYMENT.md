# Deployment Guide

## ONNX Export

### Per-Style Export (Recommended for TV/NPU)

Bakes the style ID as a constant, producing one ONNX file per style. This is optimal for NPU deployment because:
- Simpler computation graph (no embedding lookup at runtime)
- Better graph optimization opportunities
- Smaller model after constant folding

```bash
python scripts/export_onnx.py \
    --checkpoint experiments/multi_style_v1/checkpoints/best.pth \
    --mode per-style \
    --output exports/ \
    --input-height 512 --input-width 512
```

Produces:
- `exports/style_sketch.onnx` — Sketch-only model
- `exports/style_watercolor.onnx` — Watercolor-only model

### Unified Export

Single ONNX file with `style_id` as a runtime input. More flexible but slightly less NPU-optimal.

```bash
python scripts/export_onnx.py \
    --checkpoint best.pth \
    --mode unified \
    --output exports/
```

### Validation

```bash
python scripts/validate_onnx.py \
    --onnx exports/style_sketch.onnx \
    --checkpoint best.pth \
    --style sketch
```

Validates:
1. ONNX model structural validity
2. Output matches PyTorch within tolerance (<1e-4)
3. Inference benchmarks (latency)

## Model Specifications

| Property | Value |
|----------|-------|
| Input | RGB image, (1, 3, H, W), float32, [-1, 1] |
| Output | RGB image, (1, 3, H, W), float32, [-1, 1] |
| Parameters | ~2.85M |
| FP32 size | ~11 MB |
| FP16 size | ~5.5 MB |
| INT8 size | ~2.8 MB |
| Opset | 17 |
| Input resolution | Configurable (default 512×512) |

## Pre/Post-Processing

### Preprocessing (before model input)

```python
# 1. Load image as RGB uint8 (H, W, 3)
# 2. Resize to model input size (e.g., 512×512)
image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
# 3. Normalize to [-1, 1] float32
tensor = image.astype(np.float32) / 127.5 - 1.0
# 4. Transpose to NCHW
tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]
```

### Postprocessing (after model output)

```python
# 1. Output is (1, 3, H, W) float32 in [-1, 1]
output = output[0]  # Remove batch dim → (3, H, W)
# 2. Transpose to HWC
output = np.transpose(output, (1, 2, 0))
# 3. Denormalize to [0, 255] uint8
output = np.clip((output + 1.0) * 127.5, 0, 255).astype(np.uint8)
# 4. Resize back to original resolution if needed
output = cv2.resize(output, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
```

## Samsung TV Platform Integration

### Target Architecture

For Samsung Tizen-based Smart TVs with NPU:

1. **NPU Inference**: Use Samsung's Neural Processing SDK or Tizen ML API
2. **Fallback**: CPU inference via ONNX Runtime Mobile

### Quantization (Future)

For INT8 quantization targeting Samsung NPU:

```python
# Post-training quantization with ONNX Runtime
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "exports/style_sketch.onnx",
    "exports/style_sketch_int8.onnx",
    weight_type=QuantType.QInt8,
)
```

For better accuracy, use static quantization with a calibration dataset:

```python
from onnxruntime.quantization import quantize_static, CalibrationDataReader

class CalibrationReader(CalibrationDataReader):
    def __init__(self, calibration_images):
        self.images = iter(calibration_images)
    
    def get_next(self):
        try:
            return {"image": next(self.images)}
        except StopIteration:
            return None

quantize_static(
    "exports/style_sketch.onnx",
    "exports/style_sketch_int8.onnx",
    calibration_reader,
)
```

### NPU Compatibility Checklist

- [x] All channel dimensions are multiples of 32 (NPU SIMD alignment)
- [x] Standard activations only (ReLU — no GELU, SiLU, Swish)
- [x] No dynamic shapes (fixed input size for graph optimization)
- [x] Bilinear upsampling (supported in ONNX opset 11+)
- [x] BatchNorm folds into Conv during export
- [x] No custom operators or unsupported ops
- [x] FiLM conditioning uses only Mul + Add (universally supported)

### Use Case: Paused-Frame Processing

Since the use case is **paused-frame processing** (not real-time video):

- **No latency constraint**: Model can take 100ms+ per frame
- **Quality priority**: Full resolution (512×512 or higher) processing
- **Single frame**: No temporal consistency needed
- **User-triggered**: Processing happens when user pauses, not continuously

Recommended flow:
1. User pauses video → capture current frame
2. Apply preprocessing (resize, normalize)
3. Run model inference (sketch or watercolor)
4. Apply postprocessing (denormalize, resize to display)
5. Display stylized frame to user

### Memory Considerations

- Model size (FP32): ~11 MB RAM
- Input buffer (512×512): ~3 MB
- Output buffer (512×512): ~3 MB
- Intermediate activations: ~50-100 MB (peak)
- **Total estimated**: ~120 MB peak memory

This is well within the memory budget of modern Smart TVs (typically 1-4 GB available).

## Future Improvements

1. **INT8 Quantization**: Reduce model to ~2.8 MB with calibration dataset
2. **Additional Styles**: Add oil painting, cartoon, etc. by extending style embeddings
3. **Resolution Scaling**: Test with 1080p input using tiled processing
4. **Model Pruning**: Further reduce parameters with structured pruning
5. **Samsung NPU SDK**: Convert from ONNX to Samsung's native format for optimal NPU utilization
