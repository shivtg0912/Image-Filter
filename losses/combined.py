"""
Combined loss manager with style-adaptive weighting.

Combines L1, SSIM, and Edge losses with per-style weight adjustments.

Total loss formula:
    L_total = λ_l1 × L1 + λ_ssim × SSIM + λ_edge(style) × Edge

Edge weight adapts based on style:
    - Sketch: higher edge weight (edges are the primary visual feature)
    - Watercolor: lower edge weight (softer, more artistic edges)
"""

from typing import Dict

import torch
import torch.nn as nn

from losses.reconstruction import L1ReconstructionLoss
from losses.ssim import SSIMLoss
from losses.edge import EdgeConsistencyLoss


class CombinedLoss(nn.Module):
    """
    Weighted combination of reconstruction, structural, and edge losses.

    Supports style-adaptive edge loss weighting for multi-style training.

    Args:
        l1_weight: Weight for L1 reconstruction loss.
        ssim_weight: Weight for SSIM structural similarity loss.
        edge_weight_sketch: Edge loss weight for sketch style (id=0).
        edge_weight_watercolor: Edge loss weight for watercolor style (id=1).
        ssim_window_size: SSIM Gaussian window size.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        edge_weight_sketch: float = 0.3,
        edge_weight_watercolor: float = 0.1,
        ssim_window_size: int = 11,
    ):
        super().__init__()

        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.edge_weights = {
            0: edge_weight_sketch,      # sketch
            1: edge_weight_watercolor,  # watercolor
        }

        # Individual loss components
        self.l1_loss = L1ReconstructionLoss()
        self.ssim_loss = SSIMLoss(window_size=ssim_window_size)
        self.edge_loss = EdgeConsistencyLoss(in_channels=3)

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        style_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss with per-sample style-adaptive weighting.

        Args:
            predicted: (B, 3, H, W) predicted images in [-1, 1].
            target: (B, 3, H, W) target images in [-1, 1].
            style_ids: (B,) tensor of style IDs.

        Returns:
            Dictionary with:
                - "total": Combined weighted loss (scalar).
                - "l1": L1 loss component (scalar).
                - "ssim": SSIM loss component (scalar).
                - "edge": Edge consistency loss component (scalar).
        """
        # Compute individual losses
        l1 = self.l1_loss(predicted, target)
        ssim = self.ssim_loss(predicted, target)
        edge = self.edge_loss(predicted, target)

        # Compute style-adaptive edge weight as batch average
        # (handles mixed-style batches)
        edge_weight = torch.tensor(
            [self.edge_weights.get(sid.item(), 0.1) for sid in style_ids],
            device=predicted.device,
            dtype=predicted.dtype,
        ).mean()

        # Combined loss
        total = (
            self.l1_weight * l1
            + self.ssim_weight * ssim
            + edge_weight * edge
        )

        return {
            "total": total,
            "l1": l1.detach(),
            "ssim": ssim.detach(),
            "edge": edge.detach(),
            "edge_weight": edge_weight.detach(),
        }

    @classmethod
    def from_config(cls, config: dict) -> "CombinedLoss":
        """Create from configuration dictionary."""
        loss_cfg = config.get("loss", config)
        return cls(
            l1_weight=loss_cfg.get("l1_weight", 1.0),
            ssim_weight=loss_cfg.get("ssim_weight", 0.5),
            edge_weight_sketch=loss_cfg.get("edge_weight_sketch", 0.3),
            edge_weight_watercolor=loss_cfg.get("edge_weight_watercolor", 0.1),
            ssim_window_size=loss_cfg.get("ssim_window_size", 11),
        )
