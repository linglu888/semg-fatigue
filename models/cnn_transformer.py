"""CNN + Transformer Encoder model."""

import math

import torch
import torch.nn as nn

from models.base import adapt_input_channels, build_cnn_stack


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class CNNTransformer(nn.Module):
    """
    CNN local feature extraction + Transformer encoder.

    Input: [B, channels, sequence_length]
    """

    def __init__(self, config: dict, model_cfg: dict):
        super().__init__()
        self.num_channels = config["data"]["num_channels"]
        num_classes = config["data"]["num_classes"]

        cnn_channels = model_cfg.get("cnn_channels", [64, 128])
        kernel_size = model_cfg.get("kernel_size", 5)
        d_model = model_cfg.get("d_model", 128)
        nhead = model_cfg.get("nhead", 4)
        num_layers = model_cfg.get("num_layers", 2)
        dim_feedforward = model_cfg.get("dim_feedforward", 256)
        dropout = model_cfg.get("dropout", 0.2)

        self.cnn = build_cnn_stack(
            self.num_channels, cnn_channels, kernel_size, dropout
        )
        cnn_out = cnn_channels[-1]
        self.proj = (
            nn.Linear(cnn_out, d_model) if cnn_out != d_model else nn.Identity()
        )

        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = adapt_input_channels(x, self.num_channels)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        x = self.proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)
