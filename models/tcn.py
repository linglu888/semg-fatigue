"""Temporal Convolutional Network for sEMG classification."""

from typing import List, Optional

import torch
import torch.nn as nn

from model import CircularChannelConv1d, CircularGraphLayer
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


def build_circular_fusion(
    num_channels: int,
    circular_cfg: dict,
) -> Optional[nn.Module]:
    """Build optional circular channel fusion (CH8↔CH1 ring topology)."""
    if not circular_cfg.get("enabled", False):
        return None

    method = circular_cfg.get("method", "circular_padding").lower()
    if method == "circular_padding":
        return CircularChannelConv1d(
            num_channels,
            num_channels,
            kernel_size=circular_cfg.get("kernel_size", 3),
        )
    if method == "graph":
        return CircularGraphLayer(num_channels)
    if method in ("none", "disabled", "off"):
        return None

    raise ValueError(
        f"Unknown circular.method: {method}. Use circular_padding, graph, or none."
    )


def build_tcn_network(
    in_channels: int,
    num_channels_list: List[int],
    kernel_size: int,
    dilations: List[int],
    dropout: float,
) -> nn.Sequential:
    """Stack residual TCN blocks."""
    blocks = []
    prev_ch = in_channels
    for out_ch in num_channels_list:
        for dilation in dilations:
            blocks.append(
                TemporalBlock(prev_ch, out_ch, kernel_size, dilation, dropout)
            )
            prev_ch = out_ch
    return nn.Sequential(*blocks)


class TCNModel(nn.Module):
    """
    Temporal Convolutional Network with optional circular channel fusion.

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
        circular_cfg = model_cfg.get("circular", {})

        self.circular_fusion = build_circular_fusion(self.num_channels, circular_cfg)
        self.network = build_tcn_network(
            self.num_channels, num_channels_list, kernel_size, dilations, dropout
        )
        tcn_out = num_channels_list[-1]
        self.gap = GlobalAveragePooling1D()
        self.classifier = nn.Linear(tcn_out, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = adapt_input_channels(x, self.num_channels)
        if self.circular_fusion is not None:
            x = self.circular_fusion(x)
        x = self.network(x)
        x = self.gap(x)
        return self.classifier(x)


class TCNLSTMModel(nn.Module):
    """
    TCN feature extraction + BiLSTM for temporal modeling.

    Input: [B, channels, sequence_length]
    """

    def __init__(self, config: dict, model_cfg: dict):
        super().__init__()
        self.num_channels = config["data"]["num_channels"]
        num_classes = config["data"]["num_classes"]

        num_channels_list = model_cfg.get("num_channels", [64, 96])
        kernel_size = model_cfg.get("kernel_size", 5)
        dilations = model_cfg.get("dilations", [1, 2])
        hidden_size = model_cfg.get("hidden_size", 96)
        num_layers = model_cfg.get("num_layers", 1)
        bidirectional = model_cfg.get("bidirectional", True)
        dropout = model_cfg.get("dropout", 0.15)
        circular_cfg = model_cfg.get("circular", {})

        self.circular_fusion = build_circular_fusion(self.num_channels, circular_cfg)
        self.network = build_tcn_network(
            self.num_channels, num_channels_list, kernel_size, dilations, dropout
        )
        tcn_out = num_channels_list[-1]

        self.lstm = nn.LSTM(
            input_size=tcn_out,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = adapt_input_channels(x, self.num_channels)
        if self.circular_fusion is not None:
            x = self.circular_fusion(x)
        x = self.network(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        return self.classifier(lstm_out[:, -1, :])
