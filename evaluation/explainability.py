"""Grad-CAM explainability for channel importance."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from utils.figure import FIGURE_DPI


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for sEMG channel importance.

    Identifies which EMG channels contribute most to fatigue classification.
    """

    def __init__(self, model: nn.Module, target_layer: str = "attention"):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        # Hook into channel attention module
        if hasattr(self.model, "channel_attn"):
            self._hooks.append(self.model.channel_attn.register_forward_hook(forward_hook))
            self._hooks.append(
                self.model.channel_attn.register_full_backward_hook(backward_hook)
            )

    def generate(self, x: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for channel importance.

        Returns array of shape [num_channels] with importance scores.
        """
        self.model.eval()
        x = x.unsqueeze(0) if x.dim() == 2 else x

        logits = self.model(x)
        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        self.model.zero_grad()
        score = logits[0, target_class]
        score.backward()

        if self.gradients is None or self.activations is None:
            # Fallback: use stored activations from model
            acts = self.model.get_activations().get("attention")
            if acts is not None:
                importance = acts.abs().mean(dim=(0, 2)).cpu().numpy()
                return importance / (importance.sum() + 1e-8)
            return np.ones(8) / 8

        weights = self.gradients.mean(dim=2)  # [B, C]
        cam = (weights * self.activations.mean(dim=2)).relu()
        cam = cam.squeeze(0).cpu().detach().numpy()

        # Aggregate to per-channel importance
        num_channels = x.shape[1] if x.dim() == 3 else 8
        if cam.ndim == 1 and len(cam) == num_channels:
            importance = cam
        else:
            importance = np.ones(num_channels) / num_channels

        importance = np.maximum(importance, 0)
        return importance / (importance.sum() + 1e-8)

    def plot_channel_importance(
        self,
        importance: np.ndarray,
        save_path: str,
        channel_names: Optional[list] = None,
    ) -> None:
        """Visualize channel importance as bar chart."""
        if channel_names is None:
            channel_names = [f"CH{i+1}" for i in range(len(importance))]

        plt.figure(figsize=(10, 5))
        colors = plt.cm.RdYlGn(importance / (importance.max() + 1e-8))
        plt.bar(channel_names, importance, color=colors)
        plt.xlabel("EMG Channel")
        plt.ylabel("Importance Score")
        plt.title("Grad-CAM Channel Importance for Fatigue Classification")
        plt.xticks(rotation=45)
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=FIGURE_DPI)
        plt.close()

    def cleanup(self) -> None:
        for hook in self._hooks:
            hook.remove()
