"""
Encoder module for the multi-style image translation network.

Architecture:
    Conv 7×7 → BN → ReLU (initial feature extraction, large receptive field)
    3 × DownBlock: Conv 3×3 stride 2 → BN → ReLU (spatial downsampling)

Channel progression: 3 → 32 → 64 → 128 → 256
Spatial progression: 256 → 256 → 128 → 64 → 32

Uses reflection padding to reduce border artifacts.
Strided convolutions instead of pooling for NPU compatibility.
"""

from typing import List, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Convolution → BatchNorm → ReLU block with reflection padding.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.
        kernel_size: Convolution kernel size.
        stride: Convolution stride.
        padding: Reflection padding amount.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    """
    Multi-scale encoder that extracts hierarchical features.

    Outputs features at each scale for skip connections to the decoder.

    Args:
        in_channels: Number of input channels (3 for RGB).
        channels: List of channel counts for each stage.
            Default: [32, 64, 128, 256]
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: List[int] = None,
    ):
        super().__init__()

        if channels is None:
            channels = [32, 64, 128, 256]

        self.channels = channels
        layers = []

        # Initial 7×7 conv: large receptive field, no downsampling
        layers.append(ConvBlock(in_channels, channels[0], kernel_size=7, stride=1, padding=3))

        # Downsampling blocks: stride 2 convolutions
        for i in range(1, len(channels)):
            layers.append(ConvBlock(channels[i - 1], channels[i], kernel_size=3, stride=2, padding=1))

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Encode input image into multi-scale features.

        Args:
            x: (B, 3, H, W) input image tensor.

        Returns:
            Tuple of:
                - bottleneck: (B, C_last, H/8, W/8) deepest feature map.
                - skip_features: List of intermediate feature maps for decoder
                  skip connections, ordered from shallowest to deepest.
        """
        skip_features = []

        for i, layer in enumerate(self.layers):
            x = layer(x)
            # Store features before downsampling for skip connections
            # (don't include the last/bottleneck features in skips)
            if i < len(self.layers) - 1:
                skip_features.append(x)

        return x, skip_features
