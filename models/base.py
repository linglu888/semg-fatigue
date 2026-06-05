"""Shared building blocks for comparison models."""

import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    """Conv1d + BatchNorm1d + ReLU + Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class GlobalAveragePooling1D(nn.Module):
    """Global average pooling over temporal dimension."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=2)


def build_cnn_stack(
    in_channels: int,
    channels: list,
    kernel_size: int,
    dropout: float,
) -> nn.Sequential:
    """Build a stack of ConvBlock1D layers."""
    layers = []
    prev = in_channels
    for out_ch in channels:
        layers.append(ConvBlock1D(prev, out_ch, kernel_size, dropout))
        prev = out_ch
    return nn.Sequential(*layers)


def adapt_input_channels(x: torch.Tensor, num_channels: int) -> torch.Tensor:
    """
    Ensure input is [B, C, T]. Dataset returns [B, C, T] for raw mode;
    feature mode may use [B, F, 8] — permute if needed.
    """
    if x.dim() != 3:
        raise ValueError(f"Expected 3D input, got shape {tuple(x.shape)}")
    if x.size(1) == num_channels:
        return x
    if x.size(2) == num_channels:
        return x.permute(0, 2, 1)
    return x
