"""Minimal smoke test for model comparison pipeline (no full training)."""

import copy
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluation.comparison_metrics import (
    aggregate_confusion_metrics,
    aggregate_models_metrics,
    compute_averaged_confusion_metrics,
    compute_extended_metrics,
    compute_per_class_confusion_metrics,
    save_confusion_matrix_csv,
)
from models.registry import MODEL_REGISTRY, PROPOSED_MODEL_NAME, build_comparison_model
from training.comparison_trainer import ComparisonTrainer
from training.trainer import compute_class_weights
from utils.config import load_config
from utils.device import get_device
from utils.io_utils import save_metrics_json, save_train_log_csv
from utils.plotting import (
    plot_all_models_accuracy_curve,
    plot_all_models_loss_curve,
    plot_comparison_confusion_matrix,
)
from utils.seed import set_seed


def make_synthetic_loaders(config, batch_size=4, n_train=32, n_val=16, n_test=16):
    """Create synthetic [B, 8, T] loaders matching project input shape."""
    sr = config["data"]["sampling_rate"]
    window_ms = config["segmentation"]["window_length_ms"]
    seq_len = int(sr * window_ms / 1000)
    num_ch = config["data"]["num_channels"]
    num_classes = config["data"]["num_classes"]

    def _make(n):
        x = torch.randn(n, num_ch, seq_len)
        y = torch.randint(0, num_classes, (n,))
        return TensorDataset(x, y)

    train_loader = DataLoader(_make(n_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_make(n_val), batch_size=batch_size)
    test_loader = DataLoader(_make(n_test), batch_size=batch_size)
    train_samples = [(np.random.randn(seq_len, num_ch), i % num_classes) for i in range(n_train)]
    return train_loader, val_loader, test_loader, train_samples


def test_all_models_forward(config, device):
    """Test forward pass for all 7 models."""
    batch_size = 2
    sr = config["data"]["sampling_rate"]
    seq_len = int(sr * config["segmentation"]["window_length_ms"] / 1000)
    x = torch.randn(batch_size, config["data"]["num_channels"], seq_len).to(device)

    model_names = list(MODEL_REGISTRY.keys()) + [PROPOSED_MODEL_NAME]
    for name in model_names:
        model = build_comparison_model(config, name).to(device)
        logits = model(x)
        assert logits.shape == (batch_size, config["data"]["num_classes"]), (
            f"{name}: expected logits {(batch_size, config['data']['num_classes'])}, "
            f"got {tuple(logits.shape)}"
        )
        loss = torch.nn.functional.cross_entropy(
            logits, torch.randint(0, 5, (batch_size,)).to(device)
        )
        loss.backward()
        print(f"  [OK] {name}: forward + backward, loss={loss.item():.4f}")


def test_one_epoch_and_io(config, device):
    """Train 1 epoch on synthetic data and verify I/O."""
    train_loader, val_loader, test_loader, train_samples = make_synthetic_loaders(config)
    model_name = "1D-CNN"

    cfg = copy.deepcopy(config)
    cfg["training"]["num_epochs"] = 1
    cfg["training"]["min_epochs"] = 1
    cfg["training"]["early_stopping"] = {"patience": 100, "metric": "val_acc", "mode": "max", "min_delta": 0.0}

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / model_name
        model = build_comparison_model(cfg, model_name)
        weights = compute_class_weights(train_samples, cfg["data"]["num_classes"])
        trainer = ComparisonTrainer(
            model, cfg, device, class_weights=weights, output_dir=out_dir
        )
        history = trainer.fit(train_loader, val_loader)

        assert (out_dir / "best_model.pth").exists()
        assert (out_dir / "last_model.pth").exists()
        assert (out_dir / "train_log.csv").exists()
        print(f"  [OK] Training I/O: {list(out_dir.iterdir())}")

        # Evaluate
        model.load_state_dict(
            torch.load(out_dir / "best_model.pth", weights_only=False)["model_state_dict"]
        )
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                preds = model(xb.to(device)).argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(yb.numpy())
        metrics = compute_extended_metrics(np.array(all_labels), np.array(all_preds), 5)
        save_metrics_json({"test_acc": metrics["accuracy"]}, out_dir / "metrics.json")
        save_confusion_matrix_csv(metrics["confusion_matrix"], out_dir / "confusion_matrix.csv")
        plot_comparison_confusion_matrix(
            metrics["confusion_matrix"], out_dir / "confusion_matrix.png", 5
        )
        print(f"  [OK] Evaluation metrics: acc={metrics['accuracy']:.4f}")

        # Aggregate CSV
        avg_confusion = compute_averaged_confusion_metrics(
            metrics["confusion_matrix"], model_name
        )
        summary = [{
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "precision_weighted": metrics["precision_weighted"],
            "recall_weighted": metrics["recall_weighted"],
            "f1_weighted": metrics["f1_weighted"],
            "best_val_acc": trainer.best_val_acc,
            "best_epoch": trainer.best_epoch,
        }]
        root = Path(tmp)
        aggregate_models_metrics(summary, root / "all_models_metrics.csv")
        aggregate_confusion_metrics([avg_confusion], root / "all_models_confusion_metrics.csv")

        logs = {model_name: pd.read_csv(out_dir / "train_log.csv")}
        plot_all_models_loss_curve(logs, root / "all_models_loss_curve.png")
        plot_all_models_accuracy_curve(logs, root / "all_models_accuracy_curve.png")
        print(f"  [OK] Aggregate outputs in {root}")


def main():
    config = load_config("config.yaml")
    set_seed(config["training"]["seed"])
    device = get_device(config)
    print(f"Device: {device}")

    print("\n=== Test 1: All models forward + backward ===")
    test_all_models_forward(config, device)

    print("\n=== Test 2: One-epoch training + I/O + plotting ===")
    test_one_epoch_and_io(config, device)

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
