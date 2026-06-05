"""
Regenerate paper-style validation curves from existing train_log.csv files.

Does not retrain models or modify train_log.csv.

Usage:
    python replot_paper_curves.py
    python replot_paper_curves.py --comparison-dir outputs/model_comparison
"""

import argparse
import sys
from pathlib import Path

from utils.config import load_config
from utils.plotting import load_train_logs_from_dir, plot_paper_validation_curves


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
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        comparison_dir = Path(
            args.comparison_dir
            or Path(config["paths"]["output_dir"]) / "model_comparison"
        )
        if not comparison_dir.exists():
            raise FileNotFoundError(f"Comparison directory not found: {comparison_dir}")

        train_logs = load_train_logs_from_dir(comparison_dir)
        if not train_logs:
            raise FileNotFoundError(
                f"No train_log.csv found under: {comparison_dir}"
            )

        plot_paper_validation_curves(train_logs, comparison_dir)
        print(f"Loaded {len(train_logs)} model logs: {list(train_logs.keys())}")
        print(f"Saved paper figures to: {comparison_dir.resolve()}")
        print("  - validation_accuracy_curve_paper.png / .pdf")
        print("  - validation_loss_curve_paper.png / .pdf")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
