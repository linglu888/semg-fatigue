"""InceptionTime-style model for time series classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import GlobalAveragePooling1D, adapt_input_channels


class InceptionModule(nn.Module):
    """Multi-branch inception block with bottleneck and residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bottleneck_channels: int,
        kernel_sizes: list,
        dropout: float,
    ):
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1)
            if in_channels != bottleneck_channels
            else nn.Identity()
        )
        btl = bottleneck_channels if in_channels != bottleneck_channels else in_channels

        branches = []
        for ks in kernel_sizes:
            branches.append(
                nn.Sequential(
                    nn.Conv1d(btl, out_channels, kernel_size=ks, padding=ks // 2),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )
        branches.append(
            nn.Sequential(
                nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
                nn.Conv1d(btl, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
            )
        )
        self.branches = nn.ModuleList(branches)
        self.dropout = nn.Dropout(dropout)

        total_out = out_channels * (len(kernel_sizes) + 1)
        self.residual = (
            nn.Conv1d(in_channels, total_out, kernel_size=1)
            if in_channels != total_out
            else nn.Identity()
        )
        self.out_channels = total_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = self.bottleneck(x)
        branch_outs = [branch(x) for branch in self.branches]
        out = torch.cat(branch_outs, dim=1)
        out = self.dropout(out)
        return F.relu(out + residual)


class InceptionTimeModel(nn.Module):
    """
    Simplified InceptionTime for sEMG fatigue classification.

    Input: [B, channels, sequence_length]
    """

    def __init__(self, config: dict, model_cfg: dict):
        super().__init__()
        self.num_channels = config["data"]["num_channels"]
        num_classes = config["data"]["num_classes"]

        num_blocks = model_cfg.get("num_blocks", 3)
        out_channels = model_cfg.get("out_channels", 32)
        bottleneck_channels = model_cfg.get("bottleneck_channels", 32)
        kernel_sizes = model_cfg.get("kernel_sizes", [9, 19, 39])
        dropout = model_cfg.get("dropout", 0.2)

        blocks = []
        in_ch = self.num_channels
        for _ in range(num_blocks):
            module = InceptionModule(
                in_ch,
                out_channels,
                bottleneck_channels,
                kernel_sizes,
                dropout,
            )
            blocks.append(module)
            in_ch = module.out_channels

        self.blocks = nn.Sequential(*blocks)
        self.gap = GlobalAveragePooling1D()
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = adapt_input_channels(x, self.num_channels)
        x = self.blocks(x)
        x = self.gap(x)
        return self.classifier(x)
