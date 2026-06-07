"""
Sobel-based edge consistency loss.

Computes edge maps from predicted and target images using fixed Sobel
kernels, then measures L1 distance between the edge maps.

This encourages the model to preserve structural edges, particularly
important for the sketch style where edge quality is paramount.

The Sobel kernels are registered as non-trainable buffers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeConsistencyLoss(nn.Module):
    """
    Sobel edge consistency loss.

    Extracts edge maps using Sobel operators and computes L1 loss
    between predicted and target edge maps.

    The loss is computed per-channel and averaged.

    Args:
        in_channels: Number of input channels (3 for RGB).
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()

        self.in_channels = in_channels

        # Sobel kernels (fixed, non-trainable)
        sobel_x = torch.tensor(
            [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]],
            dtype=torch.float32,
        ).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[-1, -2, -1],
             [0,  0,  0],
             [1,  2,  1]],
            dtype=torch.float32,
        ).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 3)

        # Expand for all channels: (C, 1, 3, 3)
        sobel_x = sobel_x.repeat(in_channels, 1, 1, 1)
        sobel_y = sobel_y.repeat(in_channels, 1, 1, 1)

        # Register as non-trainable buffers
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _compute_edges(self, image: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient magnitude using Sobel operators.

        Args:
            image: (B, C, H, W) tensor.

        Returns:
            (B, C, H, W) edge magnitude map.
        """
        # Depthwise convolution: apply Sobel per channel
        gx = F.conv2d(image, self.sobel_x, padding=1, groups=self.in_channels)
        gy = F.conv2d(image, self.sobel_y, padding=1, groups=self.in_channels)

        # Gradient magnitude
        edges = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

        return edges

    def forward(
        self, predicted: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute edge consistency loss.

        Args:
            predicted: (B, C, H, W) predicted image in [-1, 1].
            target: (B, C, H, W) target image in [-1, 1].

        Returns:
            Scalar edge consistency loss value.
        """
        pred_edges = self._compute_edges(predicted)
        target_edges = self._compute_edges(target)

        return F.l1_loss(pred_edges, target_edges)
