"""
Differentiable SSIM (Structural Similarity Index) loss.

Custom implementation without external dependencies.
Uses Gaussian windowing for local SSIM computation.

SSIM measures structural similarity between two images based on
luminance, contrast, and structure comparison.

Loss = 1 - SSIM (minimizing loss maximizes structural similarity).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fspecial_gauss_1d(size: int, sigma: float) -> torch.Tensor:
    """
    Create 1D Gaussian kernel.

    Args:
        size: Kernel size.
        sigma: Gaussian standard deviation.

    Returns:
        (1, 1, size) normalized Gaussian kernel.
    """
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.unsqueeze(0).unsqueeze(0)  # (1, 1, size)


def _gaussian_filter(input: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """
    Apply 2D Gaussian filter using separable 1D convolutions.

    Args:
        input: (B, C, H, W) tensor.
        window: (1, 1, K) 1D Gaussian kernel.

    Returns:
        (B, C, H, W) filtered tensor.
    """
    C = input.shape[1]
    # Expand window for all channels
    window = window.to(input.device, input.dtype)
    win_1d = window.expand(C, -1, -1)  # (C, 1, K)

    # Separable filtering: horizontal then vertical
    # Horizontal: (B, C, H, W) → (B, C, H, W)
    out = F.conv1d(
        input.reshape(-1, 1, input.shape[-1]),
        window,
        padding=window.shape[-1] // 2,
    )
    out = out.reshape(input.shape[0], C, input.shape[2], -1)

    # Vertical: transpose, filter, transpose back
    out = F.conv1d(
        out.permute(0, 1, 3, 2).reshape(-1, 1, input.shape[2]),
        window,
        padding=window.shape[-1] // 2,
    )
    out = out.reshape(input.shape[0], C, input.shape[-1], -1).permute(0, 1, 3, 2)

    return out


class SSIMLoss(nn.Module):
    """
    Differentiable SSIM loss.

    Computes 1 - SSIM between predicted and target images.

    Args:
        window_size: Size of the Gaussian window for local statistics.
        sigma: Standard deviation of the Gaussian window.
        channels: Number of image channels.
        size_average: If True, return mean SSIM. If False, return per-pixel.
    """

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        channels: int = 3,
        size_average: bool = True,
    ):
        super().__init__()

        self.window_size = window_size
        self.sigma = sigma
        self.channels = channels
        self.size_average = size_average

        # Pre-compute Gaussian window
        self.register_buffer(
            "window", _fspecial_gauss_1d(window_size, sigma)
        )

        # SSIM constants for numerical stability
        self.C1 = 0.01 ** 2  # (K1 * L)^2 where L=2 for [-1,1] range, K1=0.01
        self.C2 = 0.03 ** 2  # (K2 * L)^2

    def forward(
        self, predicted: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute SSIM loss = 1 - SSIM.

        Args:
            predicted: (B, C, H, W) predicted image in [-1, 1].
            target: (B, C, H, W) target image in [-1, 1].

        Returns:
            Scalar SSIM loss value in [0, 2].
        """
        # Normalize to [0, 1] for SSIM computation
        pred = (predicted + 1.0) / 2.0
        tgt = (target + 1.0) / 2.0

        # L = 1.0 for [0,1] range
        C1 = (0.01) ** 2
        C2 = (0.03) ** 2

        # Local means
        mu_pred = _gaussian_filter(pred, self.window)
        mu_target = _gaussian_filter(tgt, self.window)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target

        # Local variances and covariance
        sigma_pred_sq = _gaussian_filter(pred ** 2, self.window) - mu_pred_sq
        sigma_target_sq = _gaussian_filter(tgt ** 2, self.window) - mu_target_sq
        sigma_pred_target = _gaussian_filter(pred * tgt, self.window) - mu_pred_target

        # Clamp for numerical stability
        sigma_pred_sq = torch.clamp(sigma_pred_sq, min=0)
        sigma_target_sq = torch.clamp(sigma_target_sq, min=0)

        # SSIM formula
        numerator = (2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)
        denominator = (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)

        ssim_map = numerator / denominator

        if self.size_average:
            return 1.0 - ssim_map.mean()
        else:
            return 1.0 - ssim_map.mean(dim=[1, 2, 3])
