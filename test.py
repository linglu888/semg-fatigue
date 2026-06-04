"""
Testing and evaluation script for sEMG fatigue classification.

Usage:
    python test.py
    python test.py --checkpoint checkpoints/best_model.pth
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import SEMGFatigueDataset, build_file_index, split_subject_dependent
from evaluation.explainability import GradCAM
from evaluation.metrics import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curves,
)
from model import build_model
from utils.config import load_config
from utils.device import format_device, get_device
from utils.logger import get_logger
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Test sEMG fatigue classifier")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Model checkpoint path (default: from config)",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Run Grad-CAM explainability analysis",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["training"]["seed"])
    logger = get_logger("test", config["paths"]["log_dir"])

    device = get_device(config)
    logger.info(f"Device: {format_device(device)}")
    checkpoint_path = args.checkpoint or config["paths"]["best_model"]

    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run train.py first."
        )

    # Build test set
    df = build_file_index(config["data"]["root_dir"])
    val_cfg = config["validation"]
    _, _, test_df = split_subject_dependent(
        df,
        val_cfg["train_ratio"],
        val_cfg["val_ratio"],
        val_cfg["test_ratio"],
        config["training"]["seed"],
    )

    # Fit scaler on full training portion for test evaluation
    train_df, _, _ = split_subject_dependent(
        df,
        val_cfg["train_ratio"],
        val_cfg["val_ratio"],
        val_cfg["test_ratio"],
        config["training"]["seed"],
    )
    train_ds = SEMGFatigueDataset(train_df, config, fit_scaler=True)
    test_ds = SEMGFatigueDataset(
        test_df, config, fit_scaler=False, scaler_stats=train_ds.scaler_stats
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
    )

    # Load model
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "config" in checkpoint:
        config = checkpoint["config"]

    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")

    # Evaluate
    num_classes = config["data"]["num_classes"]
    metrics, y_true, y_pred, y_prob = evaluate_model(
        model, test_loader, device, num_classes
    )

    logger.info("=== Test Results ===")
    logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall:    {metrics['recall']:.4f}")
    logger.info(f"F1-score:  {metrics['f1']:.4f}")
    if "auc" in metrics:
        logger.info(f"AUC:       {metrics['auc']:.4f}")

    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = [f"Fatigue {i}" for i in range(num_classes)]
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        str(output_dir / "confusion_matrix.png"),
        class_names,
    )
    plot_roc_curves(y_true, y_prob, str(output_dir / "roc_curves.png"), num_classes)

    # Save metrics
    serializable = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in metrics.items()}
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(serializable, f, indent=2)

    # Grad-CAM explainability
    if args.explain or config.get("explainability", {}).get("gradcam", False):
        logger.info("Running Grad-CAM analysis...")
        gradcam = GradCAM(model)
        importances = []

        for x, y in test_loader:
            for i in range(min(x.size(0), 5)):
                imp = gradcam.generate(x[i].to(device), target_class=y[i].item())
                importances.append(imp)

        mean_importance = np.mean(importances, axis=0)
        gradcam.plot_channel_importance(
            mean_importance,
            str(output_dir / "gradcam_channel_importance.png"),
            config["data"]["channel_names"],
        )
        gradcam.cleanup()
        logger.info("Grad-CAM plot saved.")

    logger.info(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
