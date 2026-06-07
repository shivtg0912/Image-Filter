# Dataset Creation

## Source Data: COCO 2017

The training data comes from the **COCO 2017** (Common Objects in Context) dataset, which provides ~118K training images and ~5K validation images covering diverse scenes:

- People and social activities
- Sports and outdoor activities
- Landscapes and nature
- Animals (domestic and wild)
- Buildings and urban scenes
- Indoor environments
- Food and everyday objects
- Vehicles and transportation

### Download

```bash
python scripts/download_coco.py --output ./datasets/coco2017
```

This downloads:
- `train2017.zip` (~18 GB, ~118K images)
- `val2017.zip` (~1 GB, ~5K images)

Images are JPEG format at various resolutions (typically 640×480 or similar).

## Target Generation

Since paired artistic datasets don't exist, we generate training targets algorithmically using classical image processing. This creates **paired examples**: each source image gets both a sketch and watercolor target.

### Colored Pencil Sketch Pipeline

**Module**: `data/target_generation/sketch.py`

The sketch generator produces colored pencil-sketch effects that preserve color information while adding sketch characteristics:

1. **Grayscale + Dodge Blend**: Convert to grayscale → invert → Gaussian blur → color dodge blend to create base sketch lines
2. **CLAHE Enhancement**: Contrast Limited Adaptive Histogram Equalization for richer tonal range
3. **Canny Edge Overlay**: Extract edges and blend as dark lines for sharper structural definition
4. **LAB Color Blending**: Use LAB color space to combine sketch luminance with original image color channels (a* and b* from source, L* from sketch)
5. **Bilateral Smoothing**: Final smoothing pass for pencil-stroke texture

**Parameters**:
- `color_strength=0.4`: 40% original color blended with sketch
- `blur_ksize=21`: Gaussian blur kernel for dodge blend
- `edge_strength=0.15`: Subtle edge overlay intensity

### Watercolor Pipeline

**Module**: `data/target_generation/watercolor.py`

The watercolor generator produces a painted look with smooth regions, limited palette, and vibrant colors:

1. **Bilateral Filtering (3×)**: Repeated bilateral filter passes create smooth, paint-like color regions while preserving major edges
2. **K-Means Color Quantization**: Reduce palette to 24 colors using Mini-Batch K-Means for the characteristic limited watercolor palette
3. **Adaptive Threshold Edges**: Extract structural edges and overlay on the smoothed image
4. **OpenCV Stylization**: Apply `cv2.stylization()` for paint-stroke texture
5. **HSV Saturation Boost**: Increase saturation by 25% for vibrant watercolor appearance
6. **Final Gaussian Blur**: Subtle softening for wet-edge watercolor feel

**Parameters**:
- `num_colors=24`: K-means color clusters
- `bilateral_iterations=3`: Number of smoothing passes
- `saturation_boost=1.25`: Color vibrancy multiplier

### Batch Generation

```bash
# Generate both styles for all training + validation images
python scripts/generate_all_targets.py --config configs/default.yaml

# Generate sketch targets only, limited to 1000 images
python scripts/generate_all_targets.py --styles sketch --limit 1000

# Generate with more workers for faster processing
python scripts/generate_all_targets.py --workers 16
```

Target generation uses `multiprocessing.Pool` for parallel processing. On a modern CPU:
- Sketch targets: ~0.05s per image (~40 minutes for 118K images with 8 workers)
- Watercolor targets: ~0.3s per image (~4-5 hours for 118K images with 8 workers)

### Generated Directory Structure

```
datasets/coco2017/
├── train2017/          # Original COCO images
│   ├── 000000000001.jpg
│   ├── 000000000002.jpg
│   └── ...
├── val2017/            # Original validation images
│   ├── ...
├── sketch/             # Generated sketch targets
│   ├── 000000000001.jpg
│   ├── 000000000002.jpg
│   └── ...
└── watercolor/         # Generated watercolor targets
    ├── 000000000001.jpg
    ├── 000000000002.jpg
    └── ...
```

Target filenames match source filenames for easy pairing.

## Quality Validation

After generation, verify targets visually:

```bash
python scripts/generate_all_targets.py --source datasets/coco2017/val2017 --limit 10 --verify
```

Check for:
- All target directories populated
- No corrupted images (generation failures logged to console)
- Visual quality of generated sketches and watercolors
