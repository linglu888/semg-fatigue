"""K-fold cross-validation for sEMG fatigue classification."""

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from model import build_model
from preprocessing.dataset import PreprocessedSEMGFatigueDataset
from training.trainer import Trainer

WindowSample = Tuple[np.ndarray, int]


def run_kfold_cross_validation(
    samples: List[WindowSample],
    config: dict,
    device: torch.device,
    logger=None,
) -> Dict:
    """
    Run stratified k-fold cross-validation on window samples.

    Returns summary with per-fold metrics and mean/std statistics.
    """
    cv_cfg = config["training"]["cross_validation"]
    n_folds = cv_cfg.get("n_folds", 9)
    seed = config["training"]["seed"]

    labels = np.array([s[1] for s in samples])
    windows = [s[0] for s in samples]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_results = []
    train_cfg = config["training"]
    loader_kwargs = {
        "batch_size": train_cfg["batch_size"],
        "num_workers": train_cfg["num_workers"],
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(windows, labels), start=1):
        fold_train = [(windows[i], int(labels[i])) for i in train_idx]
        fold_val = [(windows[i], int(labels[i])) for i in val_idx]

        train_ds = PreprocessedSEMGFatigueDataset(fold_train, config)
        val_ds = PreprocessedSEMGFatigueDataset(fold_val, config)
        train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

        fold_config = copy.deepcopy(config)
        fold_checkpoint = Path(config["paths"]["checkpoint_dir"]) / f"fold_{fold}_best_model.pth"
        fold_config["paths"]["best_model"] = str(fold_checkpoint)

        model = build_model(fold_config)
        trainer = Trainer(model, fold_config, device, logger)
        history = trainer.fit(train_loader, val_loader)

        best_val_acc = max(history["val_acc"]) if history["val_acc"] else 0.0
        best_val_loss = min(history["val_loss"]) if history["val_loss"] else float("inf")
        fold_result = {
            "fold": fold,
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "num_train": len(fold_train),
            "num_val": len(fold_val),
        }
        fold_results.append(fold_result)

        msg = (
            f"Fold {fold}/{n_folds} | "
            f"Best Val Acc: {best_val_acc:.4f} | Best Val Loss: {best_val_loss:.4f}"
        )
        if logger:
            logger.info(msg)
        else:
            print(f"      {msg}")

    val_accs = [r["best_val_acc"] for r in fold_results]
    val_losses = [r["best_val_loss"] for r in fold_results]

    summary = {
        "n_folds": n_folds,
        "fold_results": fold_results,
        "mean_val_acc": float(np.mean(val_accs)),
        "std_val_acc": float(np.std(val_accs)),
        "mean_val_loss": float(np.mean(val_losses)),
        "std_val_loss": float(np.std(val_losses)),
    }

    print(
        f"      {n_folds}折交叉验证: "
        f"Val Acc = {summary['mean_val_acc']:.4f} ± {summary['std_val_acc']:.4f}, "
        f"Val Loss = {summary['mean_val_loss']:.4f} ± {summary['std_val_loss']:.4f}"
    )
    return summary
