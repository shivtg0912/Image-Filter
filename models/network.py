"""
Complete multi-style image translation network.

Assembles Encoder, Bottleneck, StyleConditioner, and Decoder into a
single end-to-end model.

Forward signature:
    forward(image: Tensor[B,3,H,W], style_id: Tensor[B]) -> Tensor[B,3,H,W]

Architecture summary:
    Image (B,3,256,256)
    → Encoder: 3→32→64→128→256, skip features at 32,64,128
    → Bottleneck: 6× ResidualBlock with FiLM(γ,β)
    → Decoder: 256→128→64→32→3, skip connections from encoder
    → Output (B,3,256,256) in [-1,1]

    Style ID → Embedding(2,64) → MLP(64→256→num_blocks×256×2) → (γ,β) per block
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from models.encoder import Encoder
from models.residual import Bottleneck
from models.conditioning import StyleConditioner
from models.decoder import Decoder


class StyleTransferNet(nn.Module):
    """
    Multi-style image-to-image translation network with FiLM conditioning.

    A single model that accepts an RGB image and a style ID, producing
    the corresponding stylized output. Style information is injected via
    FiLM conditioning in the bottleneck residual blocks.

    Args:
        num_styles: Number of supported styles.
        style_embed_dim: Dimension of style embedding vectors.
        encoder_channels: Channel progression for the encoder.
        num_residual_blocks: Number of residual blocks in bottleneck.
        decoder_channels: Channel progression for the decoder.
        bottleneck_channels: Feature channels in the bottleneck.
        use_skip_connections: Whether to use encoder→decoder skip connections.
    """

    def __init__(
        self,
        num_styles: int = 2,
        style_embed_dim: int = 64,
        encoder_channels: Optional[List[int]] = None,
        num_residual_blocks: int = 6,
        decoder_channels: Optional[List[int]] = None,
        bottleneck_channels: int = 256,
        use_skip_connections: bool = True,
    ):
        super().__init__()

        if encoder_channels is None:
            encoder_channels = [32, 64, 128, 256]
        if decoder_channels is None:
            decoder_channels = [128, 64, 32]

        self.num_styles = num_styles
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        self.bottleneck_channels = bottleneck_channels

        # Encoder
        self.encoder = Encoder(
            in_channels=3,
            channels=encoder_channels,
        )

        # Style conditioner (FiLM)
        self.style_conditioner = StyleConditioner(
            num_styles=num_styles,
            embed_dim=style_embed_dim,
            channels=bottleneck_channels,
            num_blocks=num_residual_blocks,
            hidden_dim=bottleneck_channels,
        )

        # Bottleneck with FiLM-conditioned residual blocks
        self.bottleneck = Bottleneck(
            channels=bottleneck_channels,
            num_blocks=num_residual_blocks,
        )

        # Decoder with skip connections
        # Skip channels are from encoder stages (excluding the last/bottleneck stage)
        # Reversed order: deepest skip connects to first decoder block
        encoder_skip_channels = list(reversed(encoder_channels[:-1]))

        self.decoder = Decoder(
            bottleneck_channels=bottleneck_channels,
            channels=decoder_channels,
            encoder_channels=encoder_skip_channels,
            out_channels=3,
            use_skip_connections=use_skip_connections,
        )

    def forward(
        self,
        image: torch.Tensor,
        style_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate stylized image.

        Args:
            image: (B, 3, H, W) input image tensor in [-1, 1].
            style_id: (B,) integer tensor of style IDs.

        Returns:
            (B, 3, H, W) stylized output image in [-1, 1].
        """
        # Encode: extract multi-scale features
        bottleneck_features, skip_features = self.encoder(image)

        # Get FiLM parameters from style ID
        film_params = self.style_conditioner(style_id)

        # Bottleneck: FiLM-conditioned residual blocks
        bottleneck_out = self.bottleneck(bottleneck_features, film_params)

        # Decode: upsample with skip connections
        output = self.decoder(bottleneck_out, skip_features)

        return output

    def count_parameters(self) -> Dict[str, int]:
        """
        Count parameters per component.

        Returns:
            Dictionary with parameter counts for each component and total.
        """
        counts = {
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "style_conditioner": sum(p.numel() for p in self.style_conditioner.parameters()),
            "bottleneck": sum(p.numel() for p in self.bottleneck.parameters()),
            "decoder": sum(p.numel() for p in self.decoder.parameters()),
        }
        counts["total"] = sum(counts.values())
        counts["trainable"] = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        return counts

    @classmethod
    def from_config(cls, config: dict) -> "StyleTransferNet":
        """
        Create model from a configuration dictionary.

        Args:
            config: Configuration dict (model section).

        Returns:
            Initialized StyleTransferNet.
        """
        model_cfg = config.get("model", config)
        return cls(
            num_styles=model_cfg.get("num_styles", 2),
            style_embed_dim=model_cfg.get("style_embed_dim", 64),
            encoder_channels=model_cfg.get("encoder_channels", [32, 64, 128, 256]),
            num_residual_blocks=model_cfg.get("num_residual_blocks", 6),
            decoder_channels=model_cfg.get("decoder_channels", [128, 64, 32]),
            bottleneck_channels=model_cfg.get("bottleneck_channels", 256),
            use_skip_connections=model_cfg.get("use_skip_connections", True),
        )
