"""
Preprocessing script: scan dataset, build index, and preview preprocessing.

Usage:
    python preprocess.py
    python preprocess.py --config config.yaml --output outputs/file_index.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from dataset import build_file_index, load_emg_csv
from preprocessing.pipeline import PreprocessingPipeline
from utils.config import load_config
from utils.logger import get_logger


def main():
    parser = argparse.ArgumentParser(description="sEMG dataset preprocessing and indexing")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/file_index.csv",
        help="Output path for file index CSV",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=1,
        help="Number of files to preview preprocessing (0 to skip)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    logger = get_logger("preprocess", config["paths"]["log_dir"])

    root_dir = config["data"]["root_dir"]
    logger.info(f"Scanning dataset: {root_dir}")

    df = build_file_index(root_dir)
    logger.info(f"Found {len(df)} files from {df['subject_id'].nunique()} subjects")
    logger.info(f"Fatigue level distribution:\n{df['fatigue_level'].value_counts().sort_index()}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"File index saved to {output_path}")

    if args.preview > 0:
        preprocessor = PreprocessingPipeline(
            config["preprocessing"], config["data"]["sampling_rate"]
        )
        for i in range(min(args.preview, len(df))):
            row = df.iloc[i]
            signal = load_emg_csv(row["file_path"], config["data"]["num_channels"])
            processed = preprocessor.transform(signal, fit_scaler=True)
            logger.info(
                f"Preview [{i+1}] {Path(row['file_path']).name}: "
                f"raw shape={signal.shape}, processed shape={processed.shape}, "
                f"label={row['fatigue_level']}"
            )


if __name__ == "__main__":
    main()
