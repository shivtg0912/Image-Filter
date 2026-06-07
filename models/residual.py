"""
Residual block for the bottleneck.

Standard residual block with two 3×3 convolutions and skip connection.
Includes a FiLM conditioning insertion point between the second
convolution and the residual addition.

Architecture per block:
    x → ReflPad → Conv3×3 → BN → ReLU → ReflPad → Conv3×3 → BN → FiLM(γ,β) → + x
                                                                      ↑
                                                            γ · out + β
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Residual block with FiLM conditioning support.

    The block applies two convolutions with batch normalization and a skip
    connection. After the second batch norm, FiLM conditioning is applied
    via element-wise affine transformation: out = γ * out + β.

    Args:
        channels: Number of input and output channels (must be equal).
    """

    def __init__(self, channels: int):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.conv2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(channels),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor = None,
        beta: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass with optional FiLM conditioning.

        Args:
            x: (B, C, H, W) input feature map.
            gamma: (B, C) scale parameter from FiLM. If None, gamma=1.
            beta: (B, C) shift parameter from FiLM. If None, beta=0.

        Returns:
            (B, C, H, W) output feature map with skip connection.
        """
        residual = x

        out = self.conv1(x)
        out = self.conv2(out)

        # Apply FiLM conditioning: out = gamma * out + beta
        if gamma is not None and beta is not None:
            # Reshape (B, C) → (B, C, 1, 1) for broadcasting
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
            out = gamma * out + beta

        # Skip connection
        out = out + residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """
    Bottleneck composed of N residual blocks with FiLM conditioning.

    Each block receives its own (γ, β) pair from the style conditioner.

    Args:
        channels: Feature channel count.
        num_blocks: Number of residual blocks.
    """

    def __init__(self, channels: int, num_blocks: int = 6):
        super().__init__()

        self.num_blocks = num_blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(channels) for _ in range(num_blocks)
        ])

    def forward(
        self,
        x: torch.Tensor,
        film_params: list = None,
    ) -> torch.Tensor:
        """
        Forward pass through all residual blocks.

        Args:
            x: (B, C, H, W) bottleneck feature map.
            film_params: List of (gamma, beta) tuples, one per block.
                If None, no FiLM conditioning is applied.

        Returns:
            (B, C, H, W) processed feature map.
        """
        for i, block in enumerate(self.blocks):
            if film_params is not None and i < len(film_params):
                gamma, beta = film_params[i]
                x = block(x, gamma, beta)
            else:
                x = block(x)

        return x
