"""Reusable I/O utilities for model comparison experiments."""

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def save_train_log_csv(history: Dict[str, list], save_path: Path) -> None:
    """Save training log with epoch, losses, accuracies, and learning rate."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n_epochs = len(history.get("train_loss", []))
    rows = []
    for i in range(n_epochs):
        rows.append(
            {
                "epoch": i + 1,
                "train_loss": history["train_loss"][i],
                "val_loss": history["val_loss"][i],
                "train_acc": history["train_acc"][i],
                "val_acc": history["val_acc"][i],
                "learning_rate": history.get("learning_rate", [None] * n_epochs)[i],
            }
        )
    pd.DataFrame(rows).to_csv(save_path, index=False, encoding="utf-8-sig")


def save_metrics_json(metrics: Dict, save_path: Path) -> None:
    """Save model metrics as JSON."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def load_train_logs(model_dirs: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    """Load train_log.csv for each model."""
    logs = {}
    for model_name, model_dir in model_dirs.items():
        log_path = Path(model_dir) / "train_log.csv"
        if log_path.exists():
            logs[model_name] = pd.read_csv(log_path)
    return logs
