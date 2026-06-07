# Multi-Style Image-to-Image Translation System

A PyTorch-based system that converts natural images into **Sketch** or **Watercolor** artistic styles using a single multi-style neural network trained entirely from scratch. No pretrained models, feature extractors, or third-party weights are used.

## ✨ Features

- **Multi-style single network** — One model handles both Sketch and Watercolor via FiLM conditioning
- **Trained from scratch** — No VGG, CLIP, DINO, or any pretrained weights
- **Algorithmic target generation** — OpenCV-based sketch and watercolor target pipelines
- **ONNX export ready** — Per-style and unified export modes for TV/NPU deployment
- **Production training pipeline** — AMP, gradient accumulation, checkpointing, TensorBoard
- **Extensible design** — Add new styles by extending the style embedding + generating targets

## 🏗️ Architecture

```
Input (3, 256, 256) ──→ Encoder ──→ Bottleneck (6× ResBlock + FiLM) ──→ Decoder ──→ Output (3, 256, 256)
                                         ↑
                    Style ID ──→ Embedding ──→ MLP ──→ (γ, β) per block
```

- **Encoder**: 4-stage conv blocks (3→32→64→128→256), strided downsampling
- **Bottleneck**: 6 residual blocks with FiLM conditioning (γ·x + β)
- **Decoder**: 3-stage upsampling with encoder skip connections
- **Parameters**: ~2.8M total (~11 MB FP32)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download COCO 2017 Dataset

```bash
python scripts/download_coco.py --output ./datasets/coco2017
```

### 3. Generate Artistic Targets

```bash
python scripts/generate_all_targets.py --config configs/default.yaml
```

### 4. Train

```bash
python -m training.train --config configs/default.yaml
```

### 5. Inference

```bash
# PyTorch inference
python -m inference.predict --input photo.jpg --style sketch --checkpoint experiments/multi_style_v1/checkpoints/best.pth --output sketch.jpg

# ONNX export
python scripts/export_onnx.py --checkpoint experiments/multi_style_v1/checkpoints/best.pth --mode per-style --output exports/

# ONNX inference
python -m inference.onnx_inference --input photo.jpg --model exports/style_sketch.onnx --output sketch.jpg
```

## 📁 Project Structure

```
Image Filter/
├── configs/            # YAML configuration files
├── data/               # Dataset loading and target generation
│   └── target_generation/  # Sketch & watercolor algorithmic generators
├── models/             # Neural network architecture
├── losses/             # L1, SSIM, and edge consistency losses
├── training/           # Training loop, scheduler, CLI
├── evaluation/         # Metrics, evaluation, visualization
├── inference/          # PyTorch and ONNX inference
├── scripts/            # Download, generation, export scripts
├── utils/              # I/O, transforms, logging, checkpointing
└── docs/               # Detailed documentation
```

## 📊 Loss Functions

| Loss | Weight | Purpose |
|------|--------|---------|
| L1 | 1.0 | Pixel-level reconstruction fidelity |
| SSIM | 0.5 | Structural similarity preservation |
| Edge (Sketch) | 0.3 | Edge consistency for sketch quality |
| Edge (Watercolor) | 0.1 | Softer edge preservation for paint style |

## 🔧 Configuration

See [`configs/default.yaml`](configs/default.yaml) for all configurable parameters including model architecture, training hyperparameters, loss weights, and export settings. Tuned for **NVIDIA RTX 3050 (4GB VRAM)**.

## 📖 Documentation

- [Architecture Design](docs/ARCHITECTURE.md) — Network details, FiLM conditioning, parameter counts
- [Dataset Creation](docs/DATASET.md) — COCO download, sketch/watercolor target generation
- [Training Methodology](docs/TRAINING.md) — Loss functions, scheduling, monitoring
- [Deployment Guide](docs/DEPLOYMENT.md) — ONNX export, quantization, TV platform integration

## 🎨 Adding New Styles

1. Create a new target generator in `data/target_generation/`
2. Add the style name and ID to `data/dataset.py:STYLE_MAP`
3. Update `model.num_styles` in the config
4. Generate targets and retrain — no architectural changes needed

## License

MIT
