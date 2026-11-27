"""Small 2D U-Net and a slice classifier with a spatial head for Grad-CAM."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """Four-level 2D U-Net. Input is the four MRI channels stacked."""

    def __init__(self, in_channels: int = 4, n_classes: int = 4, base: int = 16):
        super().__init__()
        channels = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList()
        in_ch = in_channels
        for out_ch in channels:
            self.enc.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            [
                nn.ConvTranspose2d(channels[3], channels[2], kernel_size=2, stride=2),
                nn.ConvTranspose2d(channels[2], channels[1], kernel_size=2, stride=2),
                nn.ConvTranspose2d(channels[1], channels[0], kernel_size=2, stride=2),
            ]
        )
        self.dec = nn.ModuleList(
            [
                ConvBlock(channels[2] * 2, channels[2]),
                ConvBlock(channels[1] * 2, channels[1]),
                ConvBlock(channels[0] * 2, channels[0]),
            ]
        )
        self.head = nn.Conv2d(channels[0], n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = self.pool(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)


class ConvStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class SliceClassifier(nn.Module):
    """Binary tumor/no-tumor classifier.

    Grad-CAM is taken at ``block3`` (stride 8). ``block4`` is a same-resolution
    convolution, so the class score is not a linear function of that map and
    Grad-CAM++ can disagree with Grad-CAM.
    """

    def __init__(self, in_channels: int = 4):
        super().__init__()
        self.block1 = ConvStage(in_channels, 32, stride=2)
        self.block2 = ConvStage(32, 64, stride=2)
        self.block3 = ConvStage(64, 128, stride=2)
        self.block4 = ConvStage(128, 128, stride=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)

    @property
    def cam_layer(self) -> nn.Module:
        return self.block3
