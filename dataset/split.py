"""Window-level stratified splitting for sEMG fatigue samples."""

from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


WindowSample = Tuple[np.ndarray, int]
WindowSampleWithMeta = Tuple[np.ndarray, int, int]


def balance_samples_by_label(
    samples: List[WindowSampleWithMeta],
    seed: int = 42,
) -> List[WindowSampleWithMeta]:
    """Undersample each fatigue level to the minimum class count."""
    by_label: dict[int, list] = defaultdict(list)
    for sample in samples:
        by_label[sample[1]].append(sample)

    min_count = min(len(items) for items in by_label.values())
    rng = np.random.RandomState(seed)
    balanced: List[WindowSampleWithMeta] = []

    for label in sorted(by_label):
        items = by_label[label]
        indices = rng.choice(len(items), min_count, replace=False)
        balanced.extend(items[i] for i in indices)

    rng.shuffle(balanced)
    return balanced


def split_samples_stratified(
    samples: List[WindowSampleWithMeta],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    balance: bool = True,
) -> Tuple[List[WindowSampleWithMeta], List[WindowSampleWithMeta], List[WindowSampleWithMeta]]:
    """
    Stratified train/val/test split at window level.

    Optionally balances class counts before splitting.
    Returns (window, label, subject_id) tuples.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    assert abs(total_ratio - 1.0) < 1e-6, (
        f"train/val/test ratios must sum to 1.0, got {total_ratio}"
    )

    if balance and samples:
        samples = balance_samples_by_label(samples, seed=seed)

    labels = [s[1] for s in samples]
    indices = np.arange(len(samples))

    # LOSO inner split: train/val only (test set held out by subject)
    if test_ratio < 1e-6:
        val_size = val_ratio / (train_ratio + val_ratio)
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=seed,
            stratify=labels,
        )
        train_samples = [samples[i] for i in train_idx]
        val_samples = [samples[i] for i in val_idx]
        return train_samples, val_samples, []

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=labels,
    )

    temp_labels = [samples[i][1] for i in temp_idx]
    val_size = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1.0 - val_size),
        random_state=seed,
        stratify=temp_labels,
    )

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]
    return train_samples, val_samples, test_samples


def split_samples_loso(
    samples: List[WindowSampleWithMeta],
    test_subject_id: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    balance: bool = True,
) -> Tuple[List[WindowSampleWithMeta], List[WindowSampleWithMeta], List[WindowSampleWithMeta]]:
    """LOSO split: one subject for test, stratified train/val on remaining windows."""
    test_samples = [s for s in samples if s[2] == test_subject_id]
    train_val_samples = [s for s in samples if s[2] != test_subject_id]

    if not train_val_samples:
        raise ValueError(f"No training samples left after holding out subject {test_subject_id}")

    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_samples, val_samples, _ = split_samples_stratified(
        train_val_samples,
        train_ratio=1.0 - val_ratio_adjusted,
        val_ratio=val_ratio_adjusted,
        test_ratio=0.0,
        seed=seed,
        balance=balance,
    )
    return train_samples, val_samples, test_samples


def to_pair(sample: WindowSampleWithMeta) -> WindowSample:
    return sample[0], sample[1]


def print_split_distribution(
    train_samples: List[WindowSampleWithMeta],
    val_samples: List[WindowSampleWithMeta],
    test_samples: List[WindowSampleWithMeta],
) -> None:
    """Print label distribution for each split."""

    def count_labels(split_samples: List[WindowSampleWithMeta]) -> dict:
        counts: dict[int, int] = {}
        for sample in split_samples:
            label = sample[1]
            counts[label] = counts.get(label, 0) + 1
        return counts

    for name, split in [("训练", train_samples), ("验证", val_samples), ("测试", test_samples)]:
        dist = count_labels(split)
        if dist:
            dist_str = ", ".join(f"等级{k}={v}" for k, v in sorted(dist.items()))
            print(f"      {name}集 ({len(split)} 窗口): {dist_str}")
