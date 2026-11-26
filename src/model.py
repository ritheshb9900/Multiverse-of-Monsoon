"""Spatiotemporal Residual U-Net (Spatiotemporal Res-UNet) for numerical weather forecasting.

Architecture:
- Input:  (B, 22, 32, 36) - 18 dynamic history channels (3 days x 6 vars) + 2 static channels + 2 DOY sincos
- Output: (B, 6, 32, 36)  - 6-channel normalized residual tendency Delta Z_{t+1}
- Residual formulation: Next-day normalized state Z_{t+1} = Z_t + Delta Z_{t+1}
- Design: Lightweight multi-scale convolutional residual network with GroupNorm and SiLU
- CPU-optimized: < 1.2M parameters (~4.8 MB checkpoint), ~10 ms latency per step on modern CPU
"""
from __future__ import annotations
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from monsoon_r1.contract import NC, NLAT, NLON


class ResidualBlock(nn.Module):
    """Residual convolutional block with GroupNorm, SiLU, and skip connection."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1):
        super().__init__()
        num_groups = min(8, out_channels)
        while out_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.gn1 = nn.GroupNorm(num_groups, out_channels)
        self.act1 = nn.SiLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.gn2 = nn.GroupNorm(num_groups, out_channels)
        self.act2 = nn.SiLU(inplace=True)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups, out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act1(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act2(out + res)


class SpatiotemporalResUNet(nn.Module):
    """Spatiotemporal Residual U-Net predicting normalized atmospheric tendencies.
    
    Inputs:
        x: (B, 22, 32, 36) float32 tensor
           - channels 0..17:  3 days x 6 normalized dynamic variables
           - channels 18..19: static features (land_sea_mask, orography/1000)
           - channels 20..21: spatially broadcast Day-of-Year [sin, cos]
           
    Outputs:
        delta: (B, 6, 32, 36) float32 tensor
               Residual tendency: Z_{t+1} = x[:, 12:18, :, :] + delta
    """

    def __init__(
        self,
        in_channels: int = 22,
        out_channels: int = 6,
        base_channels: int = 32,
        t_in: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.t_in = t_in

        # Initial feature expansion: (B, 22, 32, 36) -> (B, 64, 32, 36)
        self.inc = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(inplace=True),
        )

        # Encoder Level 1: (B, 64, 32, 36)
        self.enc1 = ResidualBlock(base_channels, base_channels)

        # Downsample: (B, 64, 32, 36) -> (B, 128, 16, 18)
        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(inplace=True),
        )

        # Encoder Level 2: (B, 128, 16, 18)
        self.enc2 = ResidualBlock(base_channels * 2, base_channels * 2)

        # Bottleneck with dilated receptive field (captures synoptic monsoon dynamics across India)
        self.bottleneck1 = ResidualBlock(base_channels * 2, base_channels * 2, dilation=2)
        self.bottleneck2 = ResidualBlock(base_channels * 2, base_channels * 2, dilation=1)

        # Decoder Upsample: (B, 128, 16, 18) -> (B, 64, 32, 36)
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(inplace=True),
        )

        # Decoder fusion with skip connection: (B, 128, 32, 36) -> (B, 64, 32, 36)
        self.dec1 = ResidualBlock(base_channels * 2, base_channels)
        self.dec_refine = ResidualBlock(base_channels, base_channels)

        # Final prediction head: (B, 64, 32, 36) -> (B, 6, 32, 36)
        # Initialized with small weights so initial prediction starts near persistence (Delta Z ~ 0)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass predicting residual tendency Delta Z_{t+1}."""
        # Feature encoding
        x0 = self.inc(x)         # (B, 64, 32, 36)
        e1 = self.enc1(x0)       # (B, 64, 32, 36) (skip connection)

        d1 = self.down1(e1)      # (B, 128, 16, 18)
        e2 = self.enc2(d1)       # (B, 128, 16, 18)

        # Bottleneck
        b = self.bottleneck1(e2) # (B, 128, 16, 18)
        b = self.bottleneck2(b)  # (B, 128, 16, 18)

        # Decoding
        u1 = self.up1(b)         # (B, 64, 32, 36)
        cat1 = torch.cat([u1, e1], dim=1)  # (B, 128, 32, 36)
        dec = self.dec1(cat1)    # (B, 64, 32, 36)
        dec = self.dec_refine(dec) # (B, 64, 32, 36)

        # Output tendency
        delta = self.head(dec)   # (B, 6, 32, 36)
        return delta

    def predict_next_state(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the full next-day normalized state: Z_{t+1} = Z_t + Delta Z."""
        delta = self.forward(x)
        # Channels 12:18 are the Day t (most recent input day) normalized variables
        z_t = x[:, 12:18, :, :]
        return z_t + delta

    def count_parameters(self) -> int:
        """Return total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
