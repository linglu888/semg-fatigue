"""1D-CNN baseline for sEMG fatigue classification."""

import torch
import torch.nn as nn

from models.base import GlobalAveragePooling1D, adapt_input_channels, build_cnn_stack


class CNN1D(nn.Module):
    """
    Standard 1D-CNN classifier.

    Input: [B, channels, sequence_length]
    """

    def __init__(self, config: dict, model_cfg: dict):
        super().__init__()
        self.num_channels = config["data"]["num_channels"]
        num_classes = config["data"]["num_classes"]

        cnn_channels = model_cfg.get("cnn_channels", [64, 128, 128])
        kernel_size = model_cfg.get("kernel_size", 5)
        dropout = model_cfg.get("dropout", 0.2)

        self.cnn = build_cnn_stack(
            self.num_channels, cnn_channels, kernel_size, dropout
        )
        self.gap = GlobalAveragePooling1D()
        self.classifier = nn.Linear(cnn_channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = adapt_input_channels(x, self.num_channels)
        x = self.cnn(x)
        x = self.gap(x)
        return self.classifier(x)
