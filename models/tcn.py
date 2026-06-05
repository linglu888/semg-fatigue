"""Temporal Convolutional Network for sEMG classification."""

import torch
import torch.nn as nn

from models.base import GlobalAveragePooling1D, adapt_input_channels


class TemporalBlock(nn.Module):
    """Residual TCN block with dilated non-causal Conv1d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class TCNModel(nn.Module):
    """
    Temporal Convolutional Network with residual dilated blocks.

    Input: [B, channels, sequence_length]
    """

    def __init__(self, config: dict, model_cfg: dict):
        super().__init__()
        self.num_channels = config["data"]["num_channels"]
        num_classes = config["data"]["num_classes"]

        num_channels_list = model_cfg.get("num_channels", [64, 128, 128])
        kernel_size = model_cfg.get("kernel_size", 5)
        dilations = model_cfg.get("dilations", [1, 2, 4, 8])
        dropout = model_cfg.get("dropout", 0.2)

        blocks = []
        in_ch = self.num_channels
        for out_ch in num_channels_list:
            for dilation in dilations:
                blocks.append(
                    TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout)
                )
                in_ch = out_ch

        self.network = nn.Sequential(*blocks)
        self.gap = GlobalAveragePooling1D()
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = adapt_input_channels(x, self.num_channels)
        x = self.network(x)
        x = self.gap(x)
        return self.classifier(x)
