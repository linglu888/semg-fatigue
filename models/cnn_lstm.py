"""CNN-LSTM model without attention."""

import torch
import torch.nn as nn

from models.base import adapt_input_channels, build_cnn_stack


class CNNLSTM(nn.Module):
    """
    CNN feature extraction + BiLSTM for temporal modeling.

    Input: [B, channels, sequence_length]
    """

    def __init__(self, config: dict, model_cfg: dict):
        super().__init__()
        self.num_channels = config["data"]["num_channels"]
        num_classes = config["data"]["num_classes"]

        cnn_channels = model_cfg.get("cnn_channels", [64, 128])
        kernel_size = model_cfg.get("kernel_size", 5)
        hidden_size = model_cfg.get("hidden_size", 96)
        num_layers = model_cfg.get("num_layers", 1)
        bidirectional = model_cfg.get("bidirectional", True)
        dropout = model_cfg.get("dropout", 0.2)

        self.cnn = build_cnn_stack(
            self.num_channels, cnn_channels, kernel_size, dropout
        )
        cnn_out = cnn_channels[-1]

        self.lstm = nn.LSTM(
            input_size=cnn_out,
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
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        return self.classifier(lstm_out[:, -1, :])
