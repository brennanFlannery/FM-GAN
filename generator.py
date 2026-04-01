"""
generator.py

U-Net generator for H&E → IF panel image translation.

Architecture (default features=[64, 128, 256, 512]):
  Encoder: 3 → 64 → 128 → 256 → 512  (stride-2 conv, BatchNorm, LeakyReLU)
  Bottleneck: 512 → 512
  Decoder: 512 → 256 → 128 → 64 → 3  (ConvTranspose2d + skip cat, BatchNorm, ReLU)
  Output: Conv(1×1) → Tanh  →  range [-1, 1]

Input:  (B, in_channels,  H, W) — H&E patch, ImageNet-normalized
Output: (B, out_channels, H, W) — generated IF patch in [-1, 1]
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _EncoderBlock(nn.Module):
    """Strided downsampling block: Conv → BN → LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not use_bn),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DecoderBlock(nn.Module):
    """Upsampling block: ConvTranspose → BN → ReLU (+ optional dropout)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetGenerator(nn.Module):
    """U-Net generator for image-to-image translation.

    Args:
        in_channels:  Number of input image channels (default: 3 for RGB H&E).
        out_channels: Number of output image channels (default: 3 for RGB IF).
        features:     Channel counts for each encoder stage.
                      Decoder mirrors these in reverse.
        dropout:      Dropout rate applied to the top 3 decoder blocks (default: 0.5).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        features: list[int] | None = None,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        # --- Encoder ---
        # First block has no BatchNorm (common in pix2pix literature)
        self.enc_blocks = nn.ModuleList()
        in_ch = in_channels
        for i, f in enumerate(features):
            use_bn = i > 0
            self.enc_blocks.append(_EncoderBlock(in_ch, f, use_bn=use_bn))
            in_ch = f

        # --- Bottleneck ---
        bottleneck_ch = features[-1]
        self.bottleneck = nn.Sequential(
            nn.Conv2d(bottleneck_ch, bottleneck_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )

        # --- Decoder ---
        # Decoder channel sizes (reverse of encoder), skip connections double the input channels
        rev_features = list(reversed(features))
        self.dec_blocks = nn.ModuleList()
        in_ch = bottleneck_ch
        for i, f in enumerate(rev_features):
            # Top 3 decoder blocks get dropout to prevent early over-fitting
            use_dropout = dropout > 0.0 and i < 3
            self.dec_blocks.append(
                _DecoderBlock(in_ch, f, dropout=dropout if use_dropout else 0.0)
            )
            in_ch = f * 2  # skip connection doubles channel count

        # --- Final output conv ---
        self.final = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder — save skip feature maps
        skips: list[torch.Tensor] = []
        out = x
        for block in self.enc_blocks:
            out = block(out)
            skips.append(out)

        # Bottleneck
        out = self.bottleneck(out)

        # Decoder — concatenate skip connections in reverse order
        for block, skip in zip(self.dec_blocks, reversed(skips)):
            out = block(out)
            out = torch.cat([out, skip], dim=1)

        return self.final(out)
