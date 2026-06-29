"""Plotting utilities for model comparison experiments."""

from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils.figure import FIGURE_DPI

PAPER_FIGSIZE = (7.2, 4.8)
PAPER_DPI = 600
PAPER_LINEWIDTH = 1.6
PAPER_ALPHA = 0.85
PAPER_LEGEND_FONTSIZE = 9
SMOOTH_WINDOW = 7

MODEL_COLOR_PALETTE: Dict[str, str] = {
    "1D-CNN": "#1f77b4",
    "CNN-LSTM": "#ff7f0e",
    "CNN-GRU": "#2ca02c",
    "TCN": "#d62728",
    "Circular-TCN": "#e377c2",
    "TCN-LSTM": "#17becf",
    "InceptionTime": "#9467bd",
    "CNN-Transformer": "#8c564b",
    "Proposed CNN-LSTM-CBAM": "#000000",
    "CNN-LSTM-CBAM": "#000000",
}

MODEL_DISPLAY_ORDER: List[str] = list(MODEL_COLOR_PALETTE.keys())

DEFAULT_PAPER_MODELS: List[str] = [
    "TCN",
    "TCN-LSTM",
    "CNN-GRU",
    "InceptionTime",
    "CNN-Transformer",
    "CNN-LSTM-CBAM",
    "Circular-TCN",
]

_FALLBACK_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#000000",
]


def _ordered_model_names(model_names: List[str]) -> List[str]:
    """Return model names in fixed display order."""
    ordered = [name for name in MODEL_DISPLAY_ORDER if name in model_names]
    extras = sorted(name for name in model_names if name not in MODEL_DISPLAY_ORDER)
    return ordered + extras


def filter_train_logs(
    train_logs: Dict[str, pd.DataFrame],
    model_names: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Keep only selected models; raise if any log is missing."""
    if model_names is None:
        return train_logs
    missing = [name for name in model_names if name not in train_logs]
    if missing:
        raise FileNotFoundError(
            f"Missing train_log.csv for models: {missing}. "
            f"Available: {sorted(train_logs.keys())}"
        )
    return {name: train_logs[name] for name in model_names}


def _model_colors(model_names: List[str]) -> Dict[str, str]:
    colors = {}
    fallback_idx = 0
    for name in model_names:
        if name in MODEL_COLOR_PALETTE:
            colors[name] = MODEL_COLOR_PALETTE[name]
        else:
            colors[name] = _FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)]
            fallback_idx += 1
    return colors


def _setup_paper_style() -> None:
    """Apply publication-friendly matplotlib defaults."""
    serif_fonts = ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"]
    available = {f.name for f in mpl.font_manager.fontManager.ttflist}
    chosen = next((f for f in serif_fonts if f in available), "DejaVu Serif")

    plt.rcParams.update(
        {
            "font.family": chosen,
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "legend.fontsize": PAPER_LEGEND_FONTSIZE,
            "lines.linewidth": PAPER_LINEWIDTH,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style_paper_axes(ax: plt.Axes) -> None:
    """Remove top/right spines and apply light dashed grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25)


def _accuracy_percent(values) -> np.ndarray:
    """Convert accuracy stored as 0-1 ratio to 0-100 percent."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    return arr * 100.0 if arr.max() <= 1.0 else arr


def smooth_curve(values, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """
    Centered sliding-mean over the complete series (one value per epoch).

    All input points are kept. Each output uses a symmetric window centered
    on that epoch, with edge padding so boundary epochs are not dropped.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or window <= 1:
        return arr.copy()

    window = max(int(window), 1)
    kernel = np.ones(window, dtype=float) / window
    half = window // 2
    pad_right = window - 1 - half
    padded = np.pad(arr, (half, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def smooth_accuracy_curve(values, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """
    Peak-preserving smooth for validation accuracy.

    First compute a centered sliding mean over all epochs, then restore
    original values wherever they exceed the smoothed baseline so sharp
    validation-accuracy spikes are not flattened.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or window <= 1:
        return arr.copy()

    baseline = smooth_curve(arr, window)
    return np.maximum(arr, baseline)


def _save_paper_figure(fig: plt.Figure, save_stem: Union[str, Path]) -> None:
    """Save figure as PNG (600 dpi) and PDF."""
    save_stem = Path(save_stem)
    save_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        save_stem.with_suffix(".png"),
        dpi=PAPER_DPI,
        bbox_inches="tight",
    )
    fig.savefig(save_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _adaptive_percent_ylim(
    values,
    pad_ratio: float = 0.05,
    min_span: float = 5.0,
) -> tuple[float, float]:
    """Y-axis limits for accuracy (%) curves with padding, clamped to [0, 100]."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 100.0

    y_min, y_max = float(np.min(arr)), float(np.max(arr))
    pad = max((y_max - y_min) * pad_ratio, 2.0)
    lower = max(0.0, y_min - pad)
    upper = min(100.0, y_max + pad)

    if upper - lower < min_span:
        center = (upper + lower) / 2.0
        half = min_span / 2.0
        lower = max(0.0, center - half)
        upper = min(100.0, center + half)

    return lower, upper


def plot_validation_accuracy_curves_paper(
    train_logs: Dict[str, pd.DataFrame],
    save_stem: Union[str, Path],
    smooth_window: int = SMOOTH_WINDOW,
    smooth: bool = False,
) -> None:
    """Plot validation accuracy curves for paper figures."""
    _setup_paper_style()
    model_names = _ordered_model_names(list(train_logs.keys()))
    colors = _model_colors(model_names)

    fig, ax = plt.subplots(figsize=PAPER_FIGSIZE)
    all_y: List[float] = []
    for name in model_names:
        df = train_logs[name]
        y_raw = _accuracy_percent(df["val_acc"])
        y = (
            smooth_accuracy_curve(y_raw, window=smooth_window)
            if smooth
            else y_raw
        )
        all_y.extend(y_raw.tolist())
        all_y.extend(y.tolist())
        ax.plot(
            df["epoch"],
            y,
            color=colors[name],
            linewidth=PAPER_LINEWIDTH,
            alpha=PAPER_ALPHA,
            label=name,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Validation Accuracy Curves of Different Models")
    y_lo, y_hi = _adaptive_percent_ylim(all_y)
    ax.set_ylim(y_lo, y_hi)
    _style_paper_axes(ax)
    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.85,
        fontsize=PAPER_LEGEND_FONTSIZE,
    )
    fig.tight_layout()
    _save_paper_figure(fig, save_stem)


def plot_training_loss_curves_paper(
    train_logs: Dict[str, pd.DataFrame],
    save_stem: Union[str, Path],
    smooth_window: int = SMOOTH_WINDOW,
) -> None:
    """Plot raw training loss curves for paper figures."""
    _ = smooth_window
    _setup_paper_style()
    model_names = _ordered_model_names(list(train_logs.keys()))
    colors = _model_colors(model_names)

    fig, ax = plt.subplots(figsize=PAPER_FIGSIZE)
    for name in model_names:
        df = train_logs[name]
        ax.plot(
            df["epoch"],
            df["train_loss"],
            color=colors[name],
            linewidth=PAPER_LINEWIDTH,
            alpha=PAPER_ALPHA,
            label=name,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curves of Different Models")
    _style_paper_axes(ax)
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.85,
        fontsize=PAPER_LEGEND_FONTSIZE,
    )
    fig.tight_layout()
    _save_paper_figure(fig, save_stem)


def plot_validation_loss_curves_paper(
    train_logs: Dict[str, pd.DataFrame],
    save_stem: Union[str, Path],
    smooth_window: int = SMOOTH_WINDOW,
    smooth: bool = False,
) -> None:
    """Plot validation loss curves for paper figures."""
    _setup_paper_style()
    model_names = _ordered_model_names(list(train_logs.keys()))
    colors = _model_colors(model_names)

    fig, ax = plt.subplots(figsize=PAPER_FIGSIZE)
    for name in model_names:
        df = train_logs[name]
        y = (
            smooth_curve(df["val_loss"], window=smooth_window)
            if smooth
            else df["val_loss"]
        )
        ax.plot(
            df["epoch"],
            y,
            color=colors[name],
            linewidth=PAPER_LINEWIDTH,
            alpha=PAPER_ALPHA,
            label=name,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Validation Loss Curves of Different Models")
    _style_paper_axes(ax)
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.85,
        fontsize=PAPER_LEGEND_FONTSIZE,
    )
    fig.tight_layout()
    _save_paper_figure(fig, save_stem)


def plot_paper_validation_curves(
    train_logs: Dict[str, pd.DataFrame],
    output_dir: Union[str, Path],
    smooth_window: int = SMOOTH_WINDOW,
    model_names: Optional[List[str]] = None,
    smooth: bool = False,
) -> None:
    """Generate paper-style validation accuracy and validation loss curves (PNG + PDF)."""
    output_dir = Path(output_dir)
    logs = filter_train_logs(train_logs, model_names)
    plot_validation_accuracy_curves_paper(
        logs,
        output_dir / "validation_accuracy_curve_paper",
        smooth_window=smooth_window,
        smooth=smooth,
    )
    plot_validation_loss_curves_paper(
        logs,
        output_dir / "validation_loss_curve_paper",
        smooth_window=smooth_window,
        smooth=smooth,
    )


def load_train_logs_from_dir(comparison_dir: Union[str, Path]) -> Dict[str, pd.DataFrame]:
    """Load all train_log.csv files under model_comparison subdirectories."""
    comparison_dir = Path(comparison_dir)
    logs: Dict[str, pd.DataFrame] = {}
    for model_dir in sorted(comparison_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        log_path = model_dir / "train_log.csv"
        if log_path.exists():
            logs[model_dir.name] = pd.read_csv(log_path)
    return logs


# Backward-compatible aliases used by older scripts.
def plot_all_models_loss_curve(
    train_logs: Dict[str, pd.DataFrame],
    save_path: Path,
    **_,
) -> None:
    plot_validation_loss_curves_paper(train_logs, Path(save_path).with_suffix(""))


def plot_all_models_accuracy_curve(
    train_logs: Dict[str, pd.DataFrame],
    save_path: Path,
    **_,
) -> None:
    plot_validation_accuracy_curves_paper(train_logs, Path(save_path).with_suffix(""))


def plot_comparison_confusion_matrix(
    cm: np.ndarray,
    save_path: Path,
    num_classes: int = 5,
) -> None:
    """Plot confusion matrix with True/Predicted labels and class ids 0..4."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    class_labels = [str(i) for i in range(num_classes)]
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()
