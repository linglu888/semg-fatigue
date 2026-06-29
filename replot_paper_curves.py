"""
Regenerate paper-style validation curves from existing train_log.csv files.

Does not retrain models or modify train_log.csv.

Usage:
    python replot_paper_curves.py
    python replot_paper_curves.py --comparison-dir outputs/model_comparison
    python replot_paper_curves.py --models TCN TCN-LSTM CNN-GRU
"""

import argparse
import sys
from pathlib import Path

from evaluation.comparison_metrics import aggregate_confusion_metrics_from_dirs
from utils.config import load_config
from utils.plotting import (
    DEFAULT_PAPER_MODELS,
    load_train_logs_from_dir,
    plot_paper_validation_curves,
)
from utils.sampling_rate import list_sampling_rate_configs


def main():
    parser = argparse.ArgumentParser(
        description="Replot paper-style validation curves from existing train logs"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--comparison-dir",
        type=str,
        default=None,
        help="Directory containing per-model subfolders with train_log.csv",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=None,
        help="Use output dir for a specific sampling rate, e.g. 500",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to include (default: 7 comparison models)",
    )
    parser.add_argument(
        "--smooth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Smooth validation accuracy/loss curves (default: from config or false)",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=None,
        help="Rolling-mean window for curve smoothing (default: from config or 7)",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        curve_plot = config.get("experiment", {}).get("curve_plot", {})
        smooth = (
            args.smooth
            if args.smooth is not None
            else curve_plot.get("smooth", False)
        )
        smooth_window = (
            args.smooth_window
            if args.smooth_window is not None
            else curve_plot.get("smooth_window", 7)
        )
        if args.comparison_dir:
            comparison_dir = Path(args.comparison_dir)
        elif args.sampling_rate is not None:
            jobs = list_sampling_rate_configs(config, filter_hz=args.sampling_rate)
            comparison_dir = Path(jobs[0][1]["paths"]["output_dir"]) / "model_comparison"
        else:
            comparison_dir = Path(config["paths"]["output_dir"]) / "model_comparison"
        if not comparison_dir.exists():
            raise FileNotFoundError(f"Comparison directory not found: {comparison_dir}")

        model_names = args.models or DEFAULT_PAPER_MODELS
        train_logs = load_train_logs_from_dir(comparison_dir)
        if not train_logs:
            raise FileNotFoundError(
                f"No train_log.csv found under: {comparison_dir}"
            )

        plot_paper_validation_curves(
            train_logs,
            comparison_dir,
            smooth_window=smooth_window,
            model_names=model_names,
            smooth=smooth,
        )
        aggregate_confusion_metrics_from_dirs(
            comparison_dir,
            model_names,
            comparison_dir / "all_models_confusion_metrics.csv",
        )

        print(f"Loaded {len(model_names)} model logs: {model_names}")
        print(f"Curve smoothing: {'on' if smooth else 'off'} (window={smooth_window})")
        print(f"Saved outputs to: {comparison_dir.resolve()}")
        print("  - validation_accuracy_curve_paper.png / .pdf")
        print("  - validation_loss_curve_paper.png / .pdf")
        print("  - all_models_confusion_metrics.csv (macro-averaged accuracy/precision/recall/f1)")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
