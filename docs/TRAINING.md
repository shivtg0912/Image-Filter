# Training Methodology

## Overview

The model is trained using **supervised learning** on algorithmically generated image pairs. The training pipeline supports mixed-precision training (FP16), gradient accumulation, cosine learning rate scheduling with warmup, and comprehensive logging.

## Loss Functions

### L1 Reconstruction Loss (λ = 1.0)

Standard pixel-wise mean absolute error between predicted and target images. Primary loss for reconstruction fidelity.

```
L_l1 = mean(|predicted - target|)
```

### SSIM Loss (λ = 0.5)

Structural Similarity Index loss that measures perceptual quality based on luminance, contrast, and structure. Custom implementation using Gaussian windowing.

```
L_ssim = 1 - SSIM(predicted, target)
```

SSIM captures structural quality that L1 alone may miss, reducing blurriness and preserving visual patterns.

### Edge Consistency Loss (λ_sketch = 0.3, λ_watercolor = 0.1)

Sobel-based edge loss that compares gradient magnitude maps. Uses fixed (non-trainable) Sobel kernels applied via depthwise convolution.

```
L_edge = L1(Sobel(predicted), Sobel(target))
```

**Style-adaptive weighting**: Higher weight for sketch (where edges define the style) and lower for watercolor (where edges should be softer).

### Combined Loss

```
L_total = 1.0 × L_l1 + 0.5 × L_ssim + λ_edge(style) × L_edge
```

## Training Configuration

Optimized for **NVIDIA RTX 3050** (4 GB VRAM):

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Batch size | 8 | Fits in 4 GB VRAM with AMP |
| Gradient accumulation | 2 | Effective batch = 16 |
| Learning rate | 2e-4 | Standard for Adam on image tasks |
| Optimizer | AdamW | Weight decay for regularization |
| Weight decay | 1e-5 | Mild regularization |
| Scheduler | Cosine + Warmup | Smooth decay, stable early training |
| Warmup epochs | 5 | Prevents early instability |
| Min LR | 1e-6 | Floor for cosine decay |
| Total epochs | 100 | ~12-16 hours on RTX 3050 |
| AMP | FP16 | ~2× speedup, ~50% less VRAM |
| Gradient clipping | 1.0 | Prevents gradient explosion |

## Training Procedure

### 1. Start Training

```bash
python -m training.train --config configs/default.yaml
```

### 2. Monitor with TensorBoard

```bash
tensorboard --logdir experiments/multi_style_v1/tensorboard
```

Logged metrics:
- **Per-step**: L1, SSIM, Edge losses
- **Per-epoch**: Average train/val losses, learning rate
- **Periodic**: Generated sample images (input/target/output grids)

### 3. Resume from Checkpoint

```bash
python -m training.train --config configs/default.yaml --resume experiments/multi_style_v1/checkpoints/epoch_0050.pth
```

### 4. Quick Smoke Test

```bash
python -m training.train --config configs/default.yaml --epochs 2 --batch-size 4 --limit 100
```

## Learning Rate Schedule

```
LR
 │  ╱‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾╲
 │ ╱                            ╲
 │╱                              ╲
 │  warmup     cosine decay        ╲___
 │                                      min_lr
 └──────────────────────────────────────→ epoch
    0    5                        95  100
```

- **Epochs 0-4**: Linear warmup from 0 to 2e-4
- **Epochs 5-100**: Cosine annealing from 2e-4 to 1e-6

## Checkpointing

- Saved every 5 epochs: `epoch_0005.pth`, `epoch_0010.pth`, ...
- Best model (lowest val loss): `best.pth`
- Maximum 5 checkpoints kept (oldest pruned automatically)
- Full state saved: model, optimizer, scheduler, scaler, config

## Mixed-Style Training

During training, each image is randomly assigned either sketch or watercolor style. This means:
- Both styles share encoder and decoder weights
- Only the FiLM conditioning parameters differentiate styles
- The model learns a shared representation that works for both styles
- Edge loss weight automatically adapts based on the style in each batch

## Expected Training Progress

| Epoch | Train Loss | Val Loss | Visual Quality |
|-------|-----------|---------|----------------|
| 1-5 | ~0.5-0.8 | ~0.6-0.9 | Blurry, color-shifted |
| 10-20 | ~0.2-0.3 | ~0.25-0.35 | Structure emerging |
| 30-50 | ~0.1-0.15 | ~0.12-0.18 | Good style, some artifacts |
| 60-80 | ~0.08-0.12 | ~0.10-0.14 | Clean outputs |
| 90-100 | ~0.06-0.10 | ~0.08-0.12 | Best quality |

*Values are approximate and depend on dataset and hyperparameters.*
