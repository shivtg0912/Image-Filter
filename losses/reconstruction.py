"""
L1 reconstruction loss.

Standard pixel-wise L1 (Mean Absolute Error) loss between
predicted and target images.
"""

import torch
import torch.nn as nn


class L1ReconstructionLoss(nn.Module):
    """
    L1 reconstruction loss between predicted and target images.

    Operates on tensors in [-1, 1] range. Simple but effective
    for encouraging pixel-level fidelity to the target.
    """

    def __init__(self):
        super().__init__()
        self.loss_fn = nn.L1Loss()

    def forward(
        self, predicted: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute L1 loss.

        Args:
            predicted: (B, 3, H, W) predicted image in [-1, 1].
            target: (B, 3, H, W) target image in [-1, 1].

        Returns:
            Scalar L1 loss value.
        """
        return self.loss_fn(predicted, target)
