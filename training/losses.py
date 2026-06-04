"""Loss functions for fatigue classification."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalLoss(nn.Module):
    """
    Ordinal loss for ordered fatigue levels.

    Combines cross-entropy with a penalty on the expected class rank,
    so misclassifications farther from the true level are penalized more.
    """

    def __init__(
        self,
        num_classes: int,
        weight: Optional[torch.Tensor] = None,
        ordinal_weight: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ordinal_weight = ordinal_weight
        self.register_buffer(
            "class_ranks",
            torch.arange(num_classes, dtype=torch.float32),
        )
        self.ce = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)

        probs = F.softmax(logits, dim=-1)
        ranks = self.class_ranks.to(device=logits.device, dtype=probs.dtype)
        expected_rank = (probs * ranks).sum(dim=-1)
        ordinal_loss = F.mse_loss(expected_rank, targets.float())

        return ce_loss + self.ordinal_weight * ordinal_loss


def build_criterion(
    config: dict,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    """Build loss function from config."""
    train_cfg = config["training"]
    loss_cfg = train_cfg.get("loss", {})
    loss_type = loss_cfg.get("type", "cross_entropy").lower()
    num_classes = config["data"]["num_classes"]

    if loss_type == "ordinal":
        return OrdinalLoss(
            num_classes=num_classes,
            weight=class_weights,
            ordinal_weight=loss_cfg.get("ordinal_weight", 0.5),
        )

    return nn.CrossEntropyLoss(weight=class_weights)
