"""Training utilities: early stopping, trainer loop."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.losses import build_criterion
from utils.device import use_amp


def compute_class_weights(
    samples: List[Tuple],
    num_classes: int,
) -> torch.Tensor:
    """Inverse-frequency class weights from training samples."""
    labels = [int(s[1]) for s in samples]
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


class EarlyStopping:
    """Stop training when a validation metric stops improving."""

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.001,
        metric: str = "val_acc",
        mode: str = "max",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.metric = metric
        self.mode = mode
        self.counter = 0
        self.best_score = float("-inf") if mode == "max" else float("inf")
        self.should_stop = False

    def step(self, score: float) -> bool:
        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
            return False

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return self.should_stop


class Trainer:
    """Full training loop with mixed precision and gradient clipping."""

    def __init__(
        self,
        model: nn.Module,
        config: dict,
        device: torch.device,
        logger=None,
        class_weights: Optional[torch.Tensor] = None,
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.logger = logger

        train_cfg = config["training"]
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=train_cfg["num_epochs"]
        )

        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = build_criterion(config, class_weights).to(device)

        self.use_amp = use_amp(config, device)
        self.scaler = GradScaler(device.type, enabled=self.use_amp)

        es_cfg = train_cfg.get("early_stopping", {})
        self.early_stopping = EarlyStopping(
            patience=es_cfg.get("patience", 15),
            min_delta=es_cfg.get("min_delta", 0.001),
            metric=es_cfg.get("metric", "val_acc"),
            mode=es_cfg.get("mode", "max"),
        )
        self.min_epochs = train_cfg.get("min_epochs", 10)

        ckpt_cfg = train_cfg.get("checkpoint", {})
        self.checkpoint_metric = ckpt_cfg.get("metric", "val_acc")
        self.checkpoint_mode = ckpt_cfg.get("mode", "max")
        self.checkpoint_min_delta = ckpt_cfg.get("min_delta", 0.001)

        self.history: Dict[str, list] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }
        self.best_checkpoint_score = (
            float("-inf") if self.checkpoint_mode == "max" else float("inf")
        )
        self.best_val_acc = 0.0
        self.best_val_loss = float("inf")
        self.checkpoint_path = Path(config["paths"]["best_model"])

    def _is_checkpoint_improved(self, val_loss: float, val_acc: float) -> bool:
        if self.checkpoint_metric == "val_acc":
            score = val_acc
            if self.checkpoint_mode == "max":
                return score > self.best_checkpoint_score + self.checkpoint_min_delta
            return score < self.best_checkpoint_score - self.checkpoint_min_delta

        score = val_loss
        if self.checkpoint_mode == "min":
            return score < self.best_checkpoint_score - self.checkpoint_min_delta
        return score > self.best_checkpoint_score + self.checkpoint_min_delta

    def _update_checkpoint_score(self, val_loss: float, val_acc: float) -> float:
        if self.checkpoint_metric == "val_acc":
            score = val_acc
        else:
            score = val_loss
        self.best_checkpoint_score = score
        return score

    def _early_stop_score(self, val_loss: float, val_acc: float) -> float:
        if self.early_stopping.metric == "val_acc":
            return val_acc
        return val_loss

    def train_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in tqdm(loader, desc="Train", leave=False):
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()

            with autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()

            if self.config["training"].get("gradient_clip"):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config["training"]["gradient_clip"]
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        n = len(loader.dataset)
        return total_loss / n, correct / total

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in tqdm(loader, desc="Val", leave=False):
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            loss = self.criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        return total_loss / len(loader.dataset), correct / total

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict[str, list]:
        """Run full training with early stopping."""
        num_epochs = self.config["training"]["num_epochs"]
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, num_epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            msg = (
                f"Epoch {epoch}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )
            if self.logger:
                self.logger.info(msg)
            else:
                print(msg)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss

            if self._is_checkpoint_improved(val_loss, val_acc):
                score = self._update_checkpoint_score(val_loss, val_acc)
                torch.save(
                    {
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "checkpoint_metric": self.checkpoint_metric,
                        "checkpoint_score": score,
                        "config": self.config,
                    },
                    self.checkpoint_path,
                )
                save_msg = (
                    f"  -> 保存最佳模型 (epoch {epoch}, "
                    f"{self.checkpoint_metric}={score:.4f})"
                )
                if self.logger:
                    self.logger.info(save_msg)
                else:
                    print(save_msg)

            stop_score = self._early_stop_score(val_loss, val_acc)
            if epoch >= self.min_epochs and self.early_stopping.step(stop_score):
                stop_msg = (
                    f"Early stopping at epoch {epoch} "
                    f"({self.early_stopping.metric}={stop_score:.4f}, "
                    f"best={self.early_stopping.best_score:.4f})"
                )
                if self.logger:
                    self.logger.info(stop_msg)
                else:
                    print(stop_msg)
                break

        return self.history
