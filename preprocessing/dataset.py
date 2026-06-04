"""Preprocessed sample dataset for PyTorch DataLoader."""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from features.extractor import FeatureExtractor
from preprocessing.augmentation import SEMGAugmentation

WindowSample = Tuple[np.ndarray, int]


class PreprocessedSEMGFatigueDataset(Dataset):
    """
    Dataset backed by preprocessed window samples.

    Each sample is (window [T, C], label) already filtered and normalized.
    """

    def __init__(
        self,
        samples: List[WindowSample],
        config: dict,
        augment: bool = False,
    ):
        self.samples = samples
        self.config = config
        self.input_mode = config.get("input_mode", "raw")
        self.feature_extractor = (
            FeatureExtractor(config) if self.input_mode == "feature" else None
        )

        aug_cfg = config.get("training", {}).get("augmentation", {})
        self.augmentor: Optional[SEMGAugmentation] = None
        if augment and aug_cfg.get("enabled", False):
            seed = config.get("training", {}).get("seed")
            self.augmentor = SEMGAugmentation(aug_cfg, seed=seed)

    @classmethod
    def from_npz(cls, npz_path: str, config: dict) -> "PreprocessedSEMGFatigueDataset":
        """Load dataset from cached .npz file."""
        data = np.load(npz_path)
        windows = data["windows"]
        labels = data["labels"]
        samples = [(windows[i], int(labels[i])) for i in range(len(labels))]
        return cls(samples, config)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        window, label = self.samples[idx]

        if self.augmentor is not None:
            window = self.augmentor(window)

        if self.input_mode == "feature":
            features = self.feature_extractor.extract(window)
            x = torch.from_numpy(features).float()
        else:
            x = torch.from_numpy(window.T).float()  # [8, window_length]

        y = torch.tensor(label, dtype=torch.long)
        return x, y
