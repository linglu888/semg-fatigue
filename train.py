"""
Training script for sEMG fatigue classification.

Usage:
    python train.py
    python train.py --config config.yaml --mode subject_independent --test_subject 9
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import (
    SEMGFatigueDataset,
    build_file_index,
    split_subject_dependent,
    split_subject_independent,
)
from evaluation.metrics import plot_training_history
from model import build_model
from training.trainer import Trainer
from utils.config import load_config
from utils.device import format_device, get_device
from utils.logger import get_logger
from utils.seed import set_seed


def create_loaders(config, train_df, val_df, test_df=None):
    """Create DataLoaders with scaler fitted on training data."""
    train_ds = SEMGFatigueDataset(train_df, config, fit_scaler=True)
    scaler_stats = train_ds.scaler_stats

    val_ds = SEMGFatigueDataset(val_df, config, fit_scaler=False, scaler_stats=scaler_stats)

    train_cfg = config["training"]
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
    )

    test_loader = None
    if test_df is not None and len(test_df) > 0:
        test_ds = SEMGFatigueDataset(
            test_df, config, fit_scaler=False, scaler_stats=scaler_stats
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=train_cfg["batch_size"],
            shuffle=False,
            num_workers=train_cfg["num_workers"],
        )

    return train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description="Train sEMG fatigue classifier")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["subject_dependent", "subject_independent"],
        help="Override validation mode from config",
    )
    parser.add_argument(
        "--test_subject",
        type=int,
        default=None,
        help="Subject ID for LOSO (subject_independent mode)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    mode = args.mode or config["validation"]["mode"]
    set_seed(config["training"]["seed"])

    logger = get_logger("train", config["paths"]["log_dir"])
    device = get_device(config)
    logger.info(f"Device: {format_device(device)}, Mode: {mode}")

    df = build_file_index(config["data"]["root_dir"])
    logger.info(f"Dataset: {len(df)} files, {df['subject_id'].nunique()} subjects")

    val_cfg = config["validation"]

    if mode == "subject_independent":
        subjects = sorted(df["subject_id"].unique())
        test_subject = args.test_subject or subjects[0]
        train_val_df, test_df = split_subject_independent(df, test_subject)

        # Split train_val into train and val
        n = len(train_val_df)
        n_val = max(1, int(n * val_cfg["val_ratio"] / (val_cfg["train_ratio"] + val_cfg["val_ratio"])))
        train_df = train_val_df.iloc[:-n_val].reset_index(drop=True)
        val_df = train_val_df.iloc[-n_val:].reset_index(drop=True)

        logger.info(f"LOSO: test_subject={test_subject}, train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    else:
        train_df, val_df, test_df = split_subject_dependent(
            df,
            val_cfg["train_ratio"],
            val_cfg["val_ratio"],
            val_cfg["test_ratio"],
            config["training"]["seed"],
        )
        logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    train_loader, val_loader, test_loader = create_loaders(config, train_df, val_df, test_df)

    model = build_model(config)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = Trainer(model, config, device, logger)
    history = trainer.fit(train_loader, val_loader)

    # Save training history
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_training_history(history, str(output_dir / "training_curves.png"))

    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Best model saved to {config['paths']['best_model']}")
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
