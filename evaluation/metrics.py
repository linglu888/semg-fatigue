"""Evaluation metrics and visualization."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.figure import FIGURE_DPI


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    num_classes: int = 5,
) -> Dict:
    """Compute classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(num_classes))),
    }

    if y_prob is not None:
        y_bin = label_binarize(y_true, classes=list(range(num_classes)))
        auc_scores = []
        for i in range(num_classes):
            if y_bin[:, i].sum() > 0:
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                auc_scores.append(auc(fpr, tpr))
        metrics["auc"] = float(np.mean(auc_scores)) if auc_scores else 0.0

    return metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 5,
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and compute metrics."""
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[np.ndarray] = []

    for x, y in tqdm(loader, desc="Evaluate"):
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()

        all_preds.extend(preds.tolist())
        all_labels.extend(y.numpy().tolist())
        all_probs.extend(probs)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    metrics = compute_metrics(y_true, y_pred, y_prob, num_classes)
    return metrics, y_true, y_pred, y_prob


def plot_window_rmf_distribution(
    samples,
    save_path: str,
    num_classes: int = 5,
    title: str = "Window Count by RMF Level (0-4)",
) -> None:
    """Bar chart of window counts per RMF/fatigue level with count labels on bars."""
    from collections import Counter

    counts = Counter(int(s[1]) for s in samples)
    levels = list(range(num_classes))
    values = [counts.get(level, 0) for level in levels]

    plt.figure(figsize=(8, 6))
    colors = plt.cm.Blues(np.linspace(0.45, 0.85, num_classes))
    bars = plt.bar([str(level) for level in levels], values, color=colors, edgecolor="#333333", linewidth=0.6)

    plt.xlabel("RMF")
    plt.ylabel("Window Count")
    plt.title(title)
    plt.xticks(levels, [str(level) for level in levels])
    ymax = max(values) if values else 1
    plt.ylim(0, ymax * 1.12 if ymax > 0 else 1)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()


def plot_training_history(history: dict, save_path: str) -> None:
    """Plot loss and accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if "train_acc" in history:
        axes[1].plot(history["train_acc"], label="Train Accuracy", color="blue")
    axes[1].plot(history["val_acc"], label="Val Accuracy", color="green")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str,
    class_names: Optional[List[str]] = None,
) -> None:
    """Plot confusion matrix heatmap."""
    if class_names is None:
        class_names = [f"Level {i}" for i in range(len(cm))]

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str,
    num_classes: int = 5,
) -> None:
    """Plot one-vs-rest ROC curves."""
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"Class {i} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (One-vs-Rest)")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()
