"""
Decoder module for the multi-style image translation network.

Architecture:
    3 × UpBlock: Bilinear upsample 2× → Concat skip → Conv 3×3 → BN → ReLU
    Final: Conv 7×7 → Tanh

Uses bilinear upsampling (ONNX-compatible) instead of transposed convolutions.
Skip connections via concatenation from encoder for detail preservation.

Channel progression: 256 → 128 → 64 → 32 → 3
Spatial progression: 32 → 64 → 128 → 256
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpBlock(nn.Module):
    """
    Upsample → Concatenate skip → Conv → BN → ReLU block.

    Args:
        in_channels: Input channels (from previous decoder stage).
        skip_channels: Channels from encoder skip connection.
        out_channels: Output channels after convolution.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()

        # After concatenation, channels = in_channels + skip_channels
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(
                in_channels + skip_channels, out_channels,
                kernel_size=3, padding=0, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self, x: torch.Tensor, skip: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Upsample, concatenate skip, and convolve.

        Args:
            x: (B, C_in, H, W) input from previous stage.
            skip: (B, C_skip, 2H, 2W) encoder skip features (optional).

        Returns:
            (B, C_out, 2H, 2W) upsampled and refined features.
        """
        # Bilinear upsampling (ONNX-compatible)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        # Concatenate skip connection
        if skip is not None:
            # Handle potential size mismatches from odd dimensions
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class Decoder(nn.Module):
    """
    Multi-scale decoder with skip connections from encoder.

    Progressively upsamples while concatenating encoder features for
    detail preservation. Final 7×7 conv with Tanh outputs RGB in [-1, 1].

    Args:
        bottleneck_channels: Channel count from bottleneck output.
        channels: List of decoder channel counts per stage.
            Default: [128, 64, 32]
        encoder_channels: List of encoder channel counts for skip connections.
            Default: [128, 64, 32] (reversed order, excluding bottleneck).
        out_channels: Number of output channels (3 for RGB).
        use_skip_connections: Whether to use encoder skip connections.
    """

    def __init__(
        self,
        bottleneck_channels: int = 256,
        channels: List[int] = None,
        encoder_channels: List[int] = None,
        out_channels: int = 3,
        use_skip_connections: bool = True,
    ):
        super().__init__()

        if channels is None:
            channels = [128, 64, 32]
        if encoder_channels is None:
            encoder_channels = [128, 64, 32]

        self.use_skip_connections = use_skip_connections

        # Build upsampling blocks
        up_blocks = []
        in_ch = bottleneck_channels

        for i, out_ch in enumerate(channels):
            if use_skip_connections and i < len(encoder_channels):
                skip_ch = encoder_channels[i]
            else:
                skip_ch = 0

            up_blocks.append(UpBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch

        self.up_blocks = nn.ModuleList(up_blocks)

        # Final output convolution: 7×7 → Tanh
        self.output_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(channels[-1], out_channels, kernel_size=7, padding=0),
            nn.Tanh(),
        )

    def forward(
        self,
        x: torch.Tensor,
        skip_features: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Decode bottleneck features into output image.

        Args:
            x: (B, C_bottleneck, H, W) bottleneck features.
            skip_features: List of encoder features for skip connections,
                ordered from shallowest to deepest. Will be reversed internally
                so deepest encoder features connect to first decoder block.

        Returns:
            (B, 3, H_out, W_out) output image in [-1, 1].
        """
        # Reverse skip features: deepest encoder → first decoder block
        if skip_features is not None:
            skips = list(reversed(skip_features))
        else:
            skips = [None] * len(self.up_blocks)

        for i, up_block in enumerate(self.up_blocks):
            skip = skips[i] if (self.use_skip_connections and i < len(skips)) else None
            x = up_block(x, skip)

        return self.output_conv(x)
