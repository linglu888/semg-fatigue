"""CNN-LSTM-Attention model with circular channel topology for sEMG fatigue classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        w = x.mean(dim=2)  # [B, C]
        w = F.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w)).unsqueeze(2)  # [B, C, 1]
        return x * w


class ChannelAttention(nn.Module):
    """CBAM-style channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        avg_pool = x.mean(dim=2)
        max_pool = x.amax(dim=2)
        attn = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool)).unsqueeze(2)
        return x * attn


class CircularChannelConv1d(nn.Module):
    """
    Circular convolution across EMG channels (ring topology: CH8 ↔ CH1).
    Pads channels circularly, then mixes neighbors via 1x1 Conv1d at each time step.
    Input shape: [B, C, T]
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size // 2
        padded_in = in_channels + 2 * self.pad
        # kernel_size=1: mix channel neighbors at each time step without blurring time
        self.conv = nn.Conv1d(padded_in, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Circular pad along channel dimension: [B, C, T] -> [B, C+2*pad, T]
        x = torch.cat([x[:, -self.pad :, :], x, x[:, : self.pad, :]], dim=1)
        return self.conv(x)


class CircularGraphLayer(nn.Module):
    """
    Graph-based channel fusion for circular electrode arrangement.
    Adjacency: CH1↔CH2↔...↔CH8↔CH1
    """

    def __init__(self, num_channels: int = 8):
        super().__init__()
        self.num_channels = num_channels
        adj = torch.zeros(num_channels, num_channels)
        for i in range(num_channels):
            adj[i, (i + 1) % num_channels] = 1.0
            adj[i, (i - 1) % num_channels] = 1.0
            adj[i, i] = 1.0
        deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.register_buffer("adjacency", adj / deg)
        self.proj = nn.Linear(num_channels, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        x_t = x.permute(0, 2, 1)  # [B, T, C]
        aggregated = torch.matmul(x_t, self.adjacency.T)
        out = self.proj(aggregated)
        return out.permute(0, 2, 1)


class CNNBlock(nn.Module):
    """1D CNN block: Conv1d + BatchNorm + ReLU + Dropout (along time axis)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dropout: float = 0.3,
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


class CNNLSTMAttention(nn.Module):
    """
    CNN-LSTM-Attention for multi-channel sEMG fatigue classification.

    Input:
        raw mode    : [B, 8, T]
        feature mode: [B, F, 8]  (F = num features per channel)
    """

    def __init__(self, config: dict, input_mode: str = "raw", feature_dim: int = 12):
        super().__init__()
        self.input_mode = input_mode
        model_cfg = config["model"]
        cnn_cfg = model_cfg["cnn"]
        attn_cfg = model_cfg["attention"]
        lstm_cfg = model_cfg["lstm"]
        circular_cfg = model_cfg.get("circular", {})
        self.circular_enabled = circular_cfg.get("enabled", True)
        self.circular_method = circular_cfg.get("method", "circular_padding").lower()
        self.num_channels = config["data"]["num_channels"]

        if input_mode == "raw":
            in_channels = self.num_channels
        else:
            in_channels = feature_dim

        # Circular channel fusion (before temporal CNN); optional
        self.circular_fusion = None
        self.spatial_attn = None

        if self.circular_enabled:
            if self.circular_method == "graph":
                self.circular_fusion = CircularGraphLayer(self.num_channels)
            elif self.circular_method == "circular_padding":
                self.circular_fusion = CircularChannelConv1d(
                    self.num_channels, self.num_channels, kernel_size=3
                )
            elif self.circular_method == "spatial_attention":
                self.spatial_attn = nn.MultiheadAttention(
                    embed_dim=in_channels if input_mode == "raw" else feature_dim,
                    num_heads=4,
                    batch_first=True,
                )
            elif self.circular_method in ("none", "disabled", "off"):
                self.circular_enabled = False
            else:
                raise ValueError(
                    f"Unknown circular.method: {self.circular_method}. "
                    "Use circular_padding, spatial_attention, graph, or none."
                )

        # Temporal 1D CNN stack: [B, C, T] -> [B, cnn_out, T]
        cnn_layers = []
        prev_ch = in_channels
        for out_ch in cnn_cfg["channels"]:
            cnn_layers.append(
                CNNBlock(
                    prev_ch,
                    out_ch,
                    kernel_size=cnn_cfg["kernel_size"],
                    dropout=cnn_cfg["dropout"],
                )
            )
            prev_ch = out_ch
        self.cnn = nn.Sequential(*cnn_layers)
        cnn_out = cnn_cfg["channels"][-1]

        # Channel attention (SE / CBAM)
        attn_type = attn_cfg.get("type", "SE").upper()
        if attn_type == "CBAM":
            self.channel_attn = ChannelAttention(cnn_out, attn_cfg["reduction"])
        else:
            self.channel_attn = SEBlock(cnn_out, attn_cfg["reduction"])

        # Bi-LSTM captures fatigue evolution over time
        self.lstm = nn.LSTM(
            input_size=cnn_out,
            hidden_size=lstm_cfg["hidden_size"],
            num_layers=lstm_cfg["num_layers"],
            batch_first=True,
            bidirectional=lstm_cfg["bidirectional"],
            dropout=lstm_cfg["dropout"] if lstm_cfg["num_layers"] > 1 else 0.0,
        )

        lstm_out_dim = lstm_cfg["hidden_size"] * (2 if lstm_cfg["bidirectional"] else 1)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, model_cfg["num_classes"]),
        )

        self._activations: dict = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 8, T] for raw mode, or [B, F, 8] for feature mode
        """
        if self.input_mode == "feature":
            # [B, F, 8] -> treat 8 as channels, F as time length
            x = x.permute(0, 2, 1)  # [B, 8, F]

        # x: [B, num_channels, T]
        if self.circular_fusion is not None:
            x = self.circular_fusion(x)

        if self.spatial_attn is not None:
            x_t = x.permute(0, 2, 1)  # [B, T, C]
            x_t, _ = self.spatial_attn(x_t, x_t, x_t)
            x = x_t.permute(0, 2, 1)

        # Temporal CNN: [B, C, T] -> [B, cnn_out, T]
        x = self.cnn(x)
        self._activations["cnn"] = x.detach()

        # Channel attention: [B, cnn_out, T]
        x = self.channel_attn(x)
        self._activations["attention"] = x.detach()

        # LSTM over time: [B, T, cnn_out]
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        out = self.classifier(lstm_out[:, -1, :])
        return out

    def get_activations(self) -> dict:
        return self._activations


def describe_circular_fusion(config: dict) -> str:
    """Human-readable description of circular channel fusion setting."""
    cfg = config.get("model", {}).get("circular", {})
    if not cfg.get("enabled", True):
        return "关闭 (8通道原始信号直接进入CNN)"
    method = cfg.get("method", "circular_padding").lower()
    labels = {
        "circular_padding": "环形卷积 (circular_padding)",
        "spatial_attention": "通道自注意力 (spatial_attention)",
        "graph": "环形图卷积 (graph)",
        "none": "关闭",
    }
    return labels.get(method, method)


def build_model(config: dict) -> CNNLSTMAttention:
    """Factory function to build model from config."""
    input_mode = config.get("input_mode", "raw")
    feat_cfg = config.get("features", {})
    feature_dim = (
        len(feat_cfg.get("time_domain", []))
        + len(feat_cfg.get("freq_domain", []))
        + len(feat_cfg.get("time_freq", []))
    )
    return CNNLSTMAttention(config, input_mode=input_mode, feature_dim=feature_dim)
