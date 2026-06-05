"""Extended trainer for multi-model comparison experiments."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.trainer import Trainer
from utils.io_utils import save_train_log_csv


class ComparisonTrainer(Trainer):
    """
    Trainer that saves per-model checkpoints, logs, and learning rates.

    Extends the existing Trainer without modifying the original training flow.
    """

    def __init__(
        self,
        model: nn.Module,
        config: dict,
        device: torch.device,
        logger=None,
        class_weights: Optional[torch.Tensor] = None,
        output_dir: Optional[Path] = None,
    ):
        super().__init__(model, config, device, logger, class_weights)
        self.output_dir = Path(output_dir) if output_dir else self.checkpoint_path.parent
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.best_model_path = self.output_dir / "best_model.pth"
        self.last_model_path = self.output_dir / "last_model.pth"
        self.checkpoint_path = self.best_model_path

        self.best_epoch = 0
        self.history["learning_rate"] = []

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict[str, list]:
        """Run training and persist best/last checkpoints plus train_log.csv."""
        num_epochs = self.config["training"]["num_epochs"]

        for epoch in range(1, num_epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["learning_rate"].append(current_lr)

            msg = (
                f"Epoch {epoch}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                f"LR: {current_lr:.6f}"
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
                self.best_epoch = epoch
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
                    self.best_model_path,
                )
                save_msg = (
                    f"  -> Saved best model (epoch {epoch}, "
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

        last_epoch = len(self.history["train_loss"])
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch": last_epoch,
                "val_loss": self.history["val_loss"][-1],
                "val_acc": self.history["val_acc"][-1],
                "config": self.config,
            },
            self.last_model_path,
        )

        save_train_log_csv(self.history, self.output_dir / "train_log.csv")
        return self.history
