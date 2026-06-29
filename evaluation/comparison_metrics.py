"""Extended evaluation metrics for model comparison."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_extended_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 5,
) -> Dict:
    """Compute accuracy and macro/weighted precision, recall, F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(num_classes))
        ),
    }


def compute_per_class_confusion_metrics(
    cm: np.ndarray,
    model_name: str,
) -> List[Dict]:
    """
    Derive TP, FP, TN, FN and per-class metrics from confusion matrix.

    For multi-class: TP_i = cm[i,i], FN_i = row sum - TP, FP_i = col sum - TP.
    """
    num_classes = cm.shape[0]
    total = cm.sum()
    rows = []

    for class_id in range(num_classes):
        tp = int(cm[class_id, class_id])
        fn = int(cm[class_id, :].sum() - tp)
        fp = int(cm[:, class_id].sum() - tp)
        tn = int(total - tp - fn - fp)
        support = int(cm[class_id, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        rows.append(
            {
                "model": model_name,
                "class_id": class_id,
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "f1_score": f1,
                "support": support,
            }
        )

    return rows


def compute_averaged_confusion_metrics(
    cm: np.ndarray,
    model_name: str,
) -> Dict:
    """Macro-averaged metrics from confusion matrix (one summary row per model)."""
    per_class = compute_per_class_confusion_metrics(cm, model_name)
    return {
        "model": model_name,
        "accuracy": float(np.trace(cm) / cm.sum()),
        "precision_macro": float(np.mean([r["precision"] for r in per_class])),
        "recall_macro": float(np.mean([r["recall"] for r in per_class])),
        "f1_macro": float(np.mean([r["f1_score"] for r in per_class])),
    }


def save_confusion_matrix_csv(cm: np.ndarray, save_path: Path) -> None:
    """Save confusion matrix as CSV with row/col labels 0..N-1."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(i) for i in range(cm.shape[0])]
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.index.name = "true_label"
    df.to_csv(save_path, encoding="utf-8-sig")


def aggregate_models_metrics(rows: List[Dict], save_path: Path) -> pd.DataFrame:
    """Save all_models_metrics.csv."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "best_val_acc",
        "best_epoch",
    ]
    df = pd.DataFrame(rows)[columns]
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    return df


def load_confusion_matrix_csv(load_path: Path) -> np.ndarray:
    """Load confusion matrix saved by save_confusion_matrix_csv."""
    load_path = Path(load_path)
    df = pd.read_csv(load_path, index_col=0)
    return df.to_numpy(dtype=int)


def aggregate_confusion_metrics_from_dirs(
    comparison_dir: Path,
    model_names: List[str],
    save_path: Path,
) -> pd.DataFrame:
    """Build all_models_confusion_metrics.csv with one averaged row per model."""
    comparison_dir = Path(comparison_dir)
    rows: List[Dict] = []
    missing = []

    for model_name in model_names:
        cm_path = comparison_dir / model_name / "confusion_matrix.csv"
        if not cm_path.exists():
            missing.append(model_name)
            continue
        cm = load_confusion_matrix_csv(cm_path)
        rows.append(compute_averaged_confusion_metrics(cm, model_name))

    if missing:
        raise FileNotFoundError(
            f"Missing confusion_matrix.csv for models: {missing}"
        )
    if not rows:
        raise ValueError("No confusion matrix rows to aggregate.")

    return aggregate_confusion_metrics(rows, save_path)


def aggregate_confusion_metrics(
    all_rows: List[Dict], save_path: Path
) -> pd.DataFrame:
    """Save all_models_confusion_metrics.csv (one macro-averaged row per model)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]
    df = pd.DataFrame(all_rows)[columns]
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    return df
