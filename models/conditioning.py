"""
FiLM (Feature-wise Linear Modulation) style conditioning module.

Maps a discrete style ID to per-block (γ, β) affine parameters that
modulate feature maps in the bottleneck residual blocks.

Architecture:
    style_id (int) → nn.Embedding(num_styles, embed_dim)
                   → Linear(embed_dim, hidden_dim) → ReLU
                   → Linear(hidden_dim, num_blocks × channels × 2)
                   → reshape to [(γ₁, β₁), (γ₂, β₂), ..., (γₙ, βₙ)]

Initialization:
    - γ initialized to 1.0 (identity scaling)
    - β initialized to 0.0 (no shift)
    This ensures the network starts with identity FiLM and gradually
    learns to differentiate styles during training.
"""

from typing import List, Tuple

import torch
import torch.nn as nn


class StyleConditioner(nn.Module):
    """
    FiLM conditioning module for multi-style image translation.

    Converts a discrete style index into per-residual-block (γ, β) pairs
    for feature-wise linear modulation.

    Args:
        num_styles: Number of discrete styles (e.g., 2 for sketch + watercolor).
        embed_dim: Dimension of the style embedding vectors.
        channels: Feature channel count in the bottleneck (must match ResidualBlock).
        num_blocks: Number of residual blocks to condition.
        hidden_dim: Hidden dimension of the MLP that predicts (γ, β).
    """

    def __init__(
        self,
        num_styles: int = 2,
        embed_dim: int = 64,
        channels: int = 256,
        num_blocks: int = 6,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.num_styles = num_styles
        self.embed_dim = embed_dim
        self.channels = channels
        self.num_blocks = num_blocks

        # Style embedding table
        self.embedding = nn.Embedding(num_styles, embed_dim)

        # Total output: for each block, predict γ (channels) + β (channels)
        total_output = num_blocks * channels * 2

        # MLP: embed_dim → hidden → total_output
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, total_output),
        )

        # Initialize for identity FiLM (γ=1, β=0)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize MLP output so γ≈1, β≈0 at start of training."""
        # Initialize the final linear layer
        final_linear = self.mlp[-1]
        nn.init.zeros_(final_linear.weight)

        # Set bias: γ=1.0, β=0.0 interleaved per block
        with torch.no_grad():
            bias = final_linear.bias
            for block_idx in range(self.num_blocks):
                start = block_idx * self.channels * 2
                # γ values → 1.0
                bias[start : start + self.channels] = 1.0
                # β values → 0.0
                bias[start + self.channels : start + self.channels * 2] = 0.0

    def forward(
        self, style_id: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Compute FiLM parameters for each residual block.

        Args:
            style_id: (B,) tensor of style indices (e.g., 0=sketch, 1=watercolor).

        Returns:
            List of (gamma, beta) tuples, one per residual block.
            Each gamma and beta has shape (B, channels).
        """
        # Embed style ID → (B, embed_dim)
        embed = self.embedding(style_id)

        # MLP → (B, num_blocks * channels * 2)
        params = self.mlp(embed)

        # Reshape to per-block (γ, β) pairs
        film_params = []
        for block_idx in range(self.num_blocks):
            start = block_idx * self.channels * 2
            gamma = params[:, start : start + self.channels]
            beta = params[:, start + self.channels : start + self.channels * 2]
            film_params.append((gamma, beta))

        return film_params
