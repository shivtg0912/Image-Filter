"""
Evaluation metrics for image translation quality.

All metrics computed without pretrained models or external weights.

Metrics:
    - PSNR (Peak Signal-to-Noise Ratio)
    - SSIM (Structural Similarity Index)
    - Edge F1 (F1 score on binarized edge maps)
    - Color Histogram Intersection (watercolor color fidelity)
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Optional


def compute_psnr(
    predicted: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 2.0,
) -> float:
    """
    Compute PSNR between predicted and target images.

    Args:
        predicted: (B, C, H, W) tensor in [-1, 1].
        target: (B, C, H, W) tensor in [-1, 1].
        data_range: Range of the data (2.0 for [-1,1]).

    Returns:
        Mean PSNR in dB.
    """
    mse = F.mse_loss(predicted, target, reduction="none")
    mse = mse.mean(dim=[1, 2, 3])  # Per-sample MSE
    psnr = 10 * torch.log10((data_range ** 2) / (mse + 1e-8))
    return psnr.mean().item()


def compute_ssim_metric(
    predicted: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
) -> float:
    """
    Compute SSIM between predicted and target images.

    Uses the same implementation as the loss but returns the SSIM value
    (not 1 - SSIM).

    Args:
        predicted: (B, C, H, W) tensor in [-1, 1].
        target: (B, C, H, W) tensor in [-1, 1].
        window_size: Gaussian window size.

    Returns:
        Mean SSIM value in [0, 1].
    """
    from losses.ssim import SSIMLoss

    ssim_loss = SSIMLoss(window_size=window_size).to(predicted.device)
    with torch.no_grad():
        loss_val = ssim_loss(predicted, target)
    return (1.0 - loss_val.item())


def compute_edge_f1(
    predicted: np.ndarray,
    target: np.ndarray,
    threshold: int = 50,
) -> float:
    """
    Compute F1 score on binarized edge maps.

    Uses Canny edge detection on both images, then computes precision,
    recall, and F1 based on edge pixel overlap.

    Args:
        predicted: (H, W, 3) uint8 RGB numpy array.
        target: (H, W, 3) uint8 RGB numpy array.
        threshold: Canny threshold parameters.

    Returns:
        Edge F1 score in [0, 1].
    """
    # Convert to grayscale
    pred_gray = cv2.cvtColor(predicted, cv2.COLOR_RGB2GRAY)
    target_gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)

    # Canny edge detection
    pred_edges = cv2.Canny(pred_gray, threshold, threshold * 2)
    target_edges = cv2.Canny(target_gray, threshold, threshold * 2)

    # Binarize
    pred_binary = (pred_edges > 0).astype(np.float32)
    target_binary = (target_edges > 0).astype(np.float32)

    # Precision, Recall, F1
    tp = (pred_binary * target_binary).sum()
    fp = (pred_binary * (1 - target_binary)).sum()
    fn = ((1 - pred_binary) * target_binary).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return float(f1)


def compute_color_histogram_intersection(
    predicted: np.ndarray,
    target: np.ndarray,
    bins: int = 64,
) -> float:
    """
    Compute histogram intersection between predicted and target color distributions.

    Higher values indicate more similar color palettes.

    Args:
        predicted: (H, W, 3) uint8 RGB numpy array.
        target: (H, W, 3) uint8 RGB numpy array.
        bins: Number of histogram bins per channel.

    Returns:
        Histogram intersection score in [0, 1].
    """
    scores = []
    for c in range(3):
        hist_pred = cv2.calcHist([predicted], [c], None, [bins], [0, 256])
        hist_target = cv2.calcHist([target], [c], None, [bins], [0, 256])

        # Normalize
        hist_pred = hist_pred / (hist_pred.sum() + 1e-8)
        hist_target = hist_target / (hist_target.sum() + 1e-8)

        # Intersection
        intersection = np.minimum(hist_pred, hist_target).sum()
        scores.append(float(intersection))

    return float(np.mean(scores))


@torch.no_grad()
def evaluate_batch(
    predicted: torch.Tensor,
    target: torch.Tensor,
    metrics: list = None,
) -> Dict[str, float]:
    """
    Evaluate a batch of predictions against targets.

    Args:
        predicted: (B, C, H, W) predicted images in [-1, 1].
        target: (B, C, H, W) target images in [-1, 1].
        metrics: List of metric names to compute.
            Default: ["psnr", "ssim"]

    Returns:
        Dictionary of metric_name -> value.
    """
    if metrics is None:
        metrics = ["psnr", "ssim"]

    results = {}

    if "psnr" in metrics:
        results["psnr"] = compute_psnr(predicted, target)

    if "ssim" in metrics:
        results["ssim"] = compute_ssim_metric(predicted, target)

    return results
