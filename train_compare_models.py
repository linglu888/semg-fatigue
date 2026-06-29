"""
Unified training entry for multi-model comparison experiments.

Usage:
    python train_compare_models.py --config config.yaml
"""

import argparse
import copy
import sys
from pathlib import Path
from typing import Optional

import torch

from dataset import build_file_index
from evaluation.cross_rate_summary import save_cross_sampling_rate_summary
from evaluation.comparison_metrics import (
    aggregate_confusion_metrics,
    aggregate_models_metrics,
    compute_averaged_confusion_metrics,
    compute_extended_metrics,
    save_confusion_matrix_csv,
)
from evaluation.metrics import evaluate_model
from main import create_loaders, preprocess_and_split
from models.registry import build_comparison_model, list_comparison_models
from training.comparison_trainer import ComparisonTrainer
from training.trainer import compute_class_weights
from utils.config import load_config
from utils.device import format_device, get_device
from utils.io_utils import save_metrics_json
from utils.logger import get_logger
from utils.plotting import plot_comparison_confusion_matrix, plot_paper_validation_curves
from utils.sampling_rate import format_sampling_rate_banner, list_sampling_rate_configs
from utils.seed import set_seed


def _sanitize_dir_name(model_name: str) -> str:
    """Use model name as directory name (matches spec)."""
    return model_name


def prepare_data(config: dict, mode: str, test_subject=None):
    """Load dataset, preprocess, split once for all models."""
    df = build_file_index(config["data"]["root_dir"])
    train_samples, val_samples, test_samples, scaler_stats, loso_subject, _ = (
        preprocess_and_split(df, config, mode, test_subject)
    )
    train_loader, val_loader, test_loader = create_loaders(
        config, train_samples, val_samples, test_samples
    )
    return train_samples, train_loader, val_loader, test_loader, loso_subject


def train_single_model(
    model_name: str,
    config: dict,
    train_samples,
    train_loader,
    val_loader,
    test_loader,
    device,
    output_root: Path,
    logger,
) -> dict:
    """Train, evaluate, and save artifacts for one model."""
    set_seed(config["training"]["seed"])

    model_dir = output_root / _sanitize_dir_name(model_name)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  Training model: {model_name}")
    print(f"  Output dir: {model_dir.resolve()}")
    print(f"{'=' * 60}")

    model = build_comparison_model(config, model_name)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Device: {format_device(device)}, Parameters: {param_count:,}")

    class_weights = None
    if config["training"].get("use_class_weights", True):
        num_classes = config["data"]["num_classes"]
        class_weights = compute_class_weights(train_samples, num_classes)

    model_config = copy.deepcopy(config)
    trainer = ComparisonTrainer(
        model,
        model_config,
        device,
        logger,
        class_weights=class_weights,
        output_dir=model_dir,
    )
    history = trainer.fit(train_loader, val_loader)

    best_path = model_dir / "best_model.pth"
    if not best_path.exists():
        raise FileNotFoundError(
            f"No best checkpoint saved for {model_name} at {best_path}"
        )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    num_classes = config["data"]["num_classes"]
    _, y_true, y_pred, _ = evaluate_model(model, test_loader, device, num_classes)
    test_metrics = compute_extended_metrics(y_true, y_pred, num_classes)

    metrics_json = {
        "model": model_name,
        "sampling_rate_hz": config.get("_sampling_rate_hz", config["data"]["sampling_rate"]),
        "window_length_samples": int(
            config["segmentation"]["window_length_ms"]
            * config["data"]["sampling_rate"]
            / 1000
        ),
        "best_epoch": trainer.best_epoch,
        "best_val_acc": float(trainer.best_val_acc),
        "test_acc": test_metrics["accuracy"],
        "test_precision_macro": test_metrics["precision_macro"],
        "test_recall_macro": test_metrics["recall_macro"],
        "test_f1_macro": test_metrics["f1_macro"],
        "test_precision_weighted": test_metrics["precision_weighted"],
        "test_recall_weighted": test_metrics["recall_weighted"],
        "test_f1_weighted": test_metrics["f1_weighted"],
    }
    save_metrics_json(metrics_json, model_dir / "metrics.json")

    cm = test_metrics["confusion_matrix"]
    save_confusion_matrix_csv(cm, model_dir / "confusion_matrix.csv")
    plot_comparison_confusion_matrix(cm, model_dir / "confusion_matrix.png", num_classes)

    summary_row = {
        "model": model_name,
        "sampling_rate_hz": config.get("_sampling_rate_hz", config["data"]["sampling_rate"]),
        "accuracy": test_metrics["accuracy"],
        "precision_macro": test_metrics["precision_macro"],
        "recall_macro": test_metrics["recall_macro"],
        "f1_macro": test_metrics["f1_macro"],
        "precision_weighted": test_metrics["precision_weighted"],
        "recall_weighted": test_metrics["recall_weighted"],
        "f1_weighted": test_metrics["f1_weighted"],
        "best_val_acc": float(trainer.best_val_acc),
        "best_epoch": trainer.best_epoch,
    }
    confusion_summary = compute_averaged_confusion_metrics(cm, model_name)

    print(
        f"  Test Acc: {test_metrics['accuracy']:.4f} | "
        f"F1 (macro): {test_metrics['f1_macro']:.4f} | "
        f"Best Val Acc: {trainer.best_val_acc:.4f} (epoch {trainer.best_epoch})"
    )

    return {
        "summary": summary_row,
        "confusion_summary": confusion_summary,
        "model_dir": model_dir,
        "history": history,
    }


def run_comparison(config: dict, mode: str, test_subject=None):
    """Run full multi-model comparison pipeline for one sampling-rate config."""
    set_seed(config["training"]["seed"])
    hz = config.get("_sampling_rate_hz", config["data"]["sampling_rate"])
    logger = get_logger(f"compare_sr{hz}", config["paths"]["log_dir"])
    device = get_device(config)

    output_root = Path(config["paths"]["output_dir"]) / "model_comparison"
    output_root.mkdir(parents=True, exist_ok=True)

    model_names = list_comparison_models(config)
    print(f"\n{'#' * 70}")
    print(format_sampling_rate_banner(hz, config))
    print(f"{'#' * 70}")
    print(f"Models to train ({len(model_names)}): {model_names}")

    print("\n[1/3] Preparing dataset (shared split for all models)...")
    train_samples, train_loader, val_loader, test_loader, loso_subject = prepare_data(
        config, mode, test_subject
    )
    if loso_subject is not None:
        print(f"  LOSO test subject: {loso_subject}")
    print(
        f"  Train: {len(train_loader.dataset)} | "
        f"Val: {len(val_loader.dataset)} | "
        f"Test: {len(test_loader.dataset)}"
    )

    summary_rows = []
    confusion_summary_rows = []
    model_dirs = {}

    print("\n[2/3] Training models...")
    for model_name in model_names:
        result = train_single_model(
            model_name,
            config,
            train_samples,
            train_loader,
            val_loader,
            test_loader,
            device,
            output_root,
            logger,
        )
        summary_rows.append(result["summary"])
        confusion_summary_rows.append(result["confusion_summary"])
        model_dirs[model_name] = result["model_dir"]

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n[3/3] Aggregating results and generating comparison plots...")
    aggregate_models_metrics(summary_rows, output_root / "all_models_metrics.csv")
    aggregate_confusion_metrics(
        confusion_summary_rows, output_root / "all_models_confusion_metrics.csv"
    )

    from utils.io_utils import load_train_logs
    from utils.plotting import DEFAULT_PAPER_MODELS

    train_logs = load_train_logs(model_dirs)
    if train_logs:
        curve_plot = config.get("experiment", {}).get("curve_plot", {})
        plot_paper_validation_curves(
            train_logs,
            output_root,
            model_names=[m for m in DEFAULT_PAPER_MODELS if m in model_dirs]
            or list(model_dirs.keys()),
            smooth=curve_plot.get("smooth", False),
            smooth_window=curve_plot.get("smooth_window", 7),
        )

    print(f"\nAll comparison outputs saved to: {output_root.resolve()}")
    return summary_rows


def run_all_sampling_rate_comparisons(
    base_config: dict,
    mode: str,
    test_subject=None,
    filter_hz: Optional[int] = None,
):
    """Run model comparison for each configured sampling rate."""
    jobs = list_sampling_rate_configs(base_config, filter_hz=filter_hz)
    all_rate_results = {}

    for hz, config in jobs:
        results = run_comparison(config, mode, test_subject)
        all_rate_results[hz] = results

    if len(jobs) > 1:
        summary_path = save_cross_sampling_rate_summary(
            Path(base_config["paths"]["output_dir"]),
            all_rate_results,
        )
        print(f"\nCross-rate summary saved to: {summary_path.resolve()}")

    return all_rate_results


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare multiple sEMG fatigue classification models"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["subject_dependent", "subject_independent"],
    )
    parser.add_argument("--test_subject", type=int, default=None)
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=None,
        help="Run only one sampling rate (Hz), e.g. 200, 500, 1000",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        mode = args.mode or config["validation"]["mode"]
        run_all_sampling_rate_comparisons(
            config, mode, args.test_subject, filter_hz=args.sampling_rate
        )
    except FileNotFoundError as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except (ValueError, KeyError, RuntimeError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
