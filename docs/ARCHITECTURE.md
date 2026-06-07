# Network Architecture

## Overview

The StyleTransferNet is a lightweight encoder-decoder network with FiLM-conditioned residual blocks in the bottleneck. It accepts an RGB image and a discrete style ID, producing the corresponding stylized output.

## Architecture Diagram

```
Input Image (B, 3, 256, 256)
        │
   ┌────▼─────────────┐
   │    ENCODER        │
   │                   │
   │  Conv 7×7, 3→32   │  (B, 32, 256, 256)  ──── skip_0
   │  Conv 3×3, 32→64  │  (B, 64, 128, 128)  ──── skip_1  (stride 2)
   │  Conv 3×3, 64→128 │  (B, 128, 64, 64)   ──── skip_2  (stride 2)
   │  Conv 3×3, 128→256│  (B, 256, 32, 32)           (stride 2)
   └────┬─────────────┘
        │
   ┌────▼─────────────────────────┐
   │    BOTTLENECK                 │
   │                               │
   │  6× ResidualBlock:            │
   │    Conv3×3 → BN → ReLU       │
   │    Conv3×3 → BN              │
   │    FiLM: γ·x + β             │  ← Style conditioning
   │    + skip connection          │
   │    ReLU                       │
   └────┬─────────────────────────┘
        │
   ┌────▼─────────────┐
   │    DECODER        │
   │                   │
   │  Up2× + cat skip_2│  Conv 384→128  (B, 128, 64, 64)
   │  Up2× + cat skip_1│  Conv 192→64   (B, 64, 128, 128)
   │  Up2× + cat skip_0│  Conv 96→32    (B, 32, 256, 256)
   │  Conv 7×7, 32→3   │  Tanh          (B, 3, 256, 256)
   └────┬─────────────┘
        │
   Output Image (B, 3, 256, 256)  in [-1, 1]


   STYLE CONDITIONING PATH:

   Style ID (int) ──→ nn.Embedding(2, 64)
                    ──→ Linear(64, 256) + ReLU
                    ──→ Linear(256, 6 × 256 × 2 = 3072)
                    ──→ reshape to 6 × (γ[256], β[256])
```

## FiLM Conditioning

FiLM (Feature-wise Linear Modulation) applies per-channel affine transformations to feature maps:

```
output = γ ⊙ features + β
```

Where:
- `γ` (gamma): Scale parameter, shape `(B, 256)`, initialized to **1.0**
- `β` (beta): Shift parameter, shape `(B, 256)`, initialized to **0.0**
- `⊙`: Element-wise multiplication (broadcast over spatial dims)

### Why FiLM over AdaIN?

| Aspect | FiLM | AdaIN |
|--------|------|-------|
| Operations | Mul + Add | InstanceNorm + Mul + Add |
| ONNX compatibility | ★★★★★ | ★★★★☆ |
| NPU efficiency | ★★★★★ | ★★★☆☆ |
| Best for | Discrete conditioning | Continuous style transfer |
| Complexity | Very low | Medium |

FiLM is chosen because:
1. Our style space is **discrete** (sketch=0, watercolor=1)
2. Only uses `Mul` and `Add` ops — universally supported by NPU compilers
3. Identity initialization (γ=1, β=0) ensures stable training start
4. Adding a new style only requires one new embedding row

## Skip Connections

Encoder features are connected to decoder via **concatenation** (not addition):

```
decoder_input = concat(upsampled_features, encoder_features)
```

This provides the decoder with both high-level semantics (from upsampled features) and fine-grained details (from encoder features), which is crucial for preserving edges and textures in the output.

## Parameter Count

| Component | Parameters | Size (FP32) |
|-----------|-----------|-------------|
| Encoder | ~430K | 1.7 MB |
| Style Conditioner | ~85K | 0.3 MB |
| Bottleneck (6 blocks) | ~1.18M | 4.5 MB |
| Decoder | ~1.15M | 4.4 MB |
| **Total** | **~2.85M** | **~11 MB** |

After quantization (INT8): ~2.8 MB

## Layer Details

### Encoder Layers

| Layer | Kernel | Stride | Padding | Input → Output |
|-------|--------|--------|---------|-----------------|
| Conv1 | 7×7 | 1 | 3 (reflect) | 3→32 |
| Conv2 | 3×3 | 2 | 1 (reflect) | 32→64 |
| Conv3 | 3×3 | 2 | 1 (reflect) | 64→128 |
| Conv4 | 3×3 | 2 | 1 (reflect) | 128→256 |

All followed by BatchNorm + ReLU.

### Residual Block

```
x ──→ ReflPad(1) → Conv3×3 → BN → ReLU → ReflPad(1) → Conv3×3 → BN → FiLM(γ,β) → (+) → ReLU
  └──────────────────────────────────────────────────────────────────────────────────→ (skip)
```

### Decoder Layers

| Layer | Operation | Skip | Input → Output |
|-------|-----------|------|-----------------|
| Up1 | Bilinear 2× + Cat | 128ch | (256+128)→128 |
| Up2 | Bilinear 2× + Cat | 64ch | (128+64)→64 |
| Up3 | Bilinear 2× + Cat | 32ch | (64+32)→32 |
| Out | Conv 7×7 + Tanh | — | 32→3 |

## ONNX Compatibility

All operations are ONNX-safe:
- Convolutions (standard)
- BatchNorm (folds into Conv during export)
- ReLU (standard activation)
- ReflectionPad2d (supported in opset 17)
- Bilinear interpolate (supported in opset 11+)
- Embedding lookup (supported as Gather op)
- Linear layers (MatMul + Add)
- Element-wise Mul and Add (FiLM)
