"""Dataset loading and indexing for sEMG fatigue classification."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from features.extractor import FeatureExtractor
from preprocessing.pipeline import PreprocessingPipeline


# Filename pattern: subjectID_weight_fatigueType_fatigueLevel_data.csv
FILENAME_PATTERN = re.compile(
    r"(?P<subject_id>\d+)_(?P<weight>[\d.]+)_(?P<fatigue_type>[a-zA-Z]+)_fatigue_(?P<fatigue_level>\d+)_data\.csv"
)


def build_file_index(root_dir: str) -> pd.DataFrame:
    """
    Recursively traverse dataset and build metadata dataframe.

    Returns columns: file_path, subject_id, weight, fatigue_type, fatigue_level
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root_dir}")

    records: List[Dict] = []
    for csv_path in root.rglob("*_data.csv"):
        match = FILENAME_PATTERN.match(csv_path.name)
        if match is None:
            continue

        records.append(
            {
                "file_path": str(csv_path.resolve()),
                "subject_id": int(match.group("subject_id")),
                "weight": float(match.group("weight")),
                "fatigue_type": match.group("fatigue_type"),
                "fatigue_level": int(match.group("fatigue_level")),
            }
        )

    if not records:
        raise ValueError(f"No valid CSV files found under {root_dir}")

    df = pd.DataFrame(records)
    df = df.sort_values(["subject_id", "weight", "fatigue_type", "fatigue_level"]).reset_index(
        drop=True
    )
    return df


def load_emg_csv(file_path: str, num_channels: int = 8) -> np.ndarray:
    """
    Load 8-channel sEMG from CSV.

    Returns array of shape [num_samples, num_channels].
    """
    df = pd.read_csv(file_path)
    channel_cols = [f"CH{i}" for i in range(1, num_channels + 1)]

    if all(col in df.columns for col in channel_cols):
        signal = df[channel_cols].values.astype(np.float32)
    elif df.shape[1] >= num_channels:
        signal = df.iloc[:, :num_channels].values.astype(np.float32)
    else:
        raise ValueError(f"Expected at least {num_channels} channels in {file_path}")

    return signal


def split_subject_dependent(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Random train/val/test split at file level."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_df = shuffled.iloc[:n_train].reset_index(drop=True)
    val_df = shuffled.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = shuffled.iloc[n_train + n_val :].reset_index(drop=True)
    return train_df, val_df, test_df


def split_subject_independent(
    df: pd.DataFrame, test_subject_id: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-One-Subject-Out (LOSO) split."""
    test_df = df[df["subject_id"] == test_subject_id].reset_index(drop=True)
    train_val_df = df[df["subject_id"] != test_subject_id].reset_index(drop=True)
    return train_val_df, test_df


class SEMGFatigueDataset(Dataset):
    """PyTorch dataset for sEMG fatigue classification."""

    def __init__(
        self,
        file_df: pd.DataFrame,
        config: dict,
        fit_scaler: bool = False,
        scaler_stats: Optional[dict] = None,
    ):
        self.file_df = file_df.reset_index(drop=True)
        self.config = config
        self.input_mode = config.get("input_mode", "raw")

        seg = config["segmentation"]
        sr = config["data"]["sampling_rate"]
        self.window_length = int(seg["window_length_ms"] * sr / 1000)
        self.stride = int(self.window_length * (1 - seg["overlap_ratio"]))

        self.preprocessor = PreprocessingPipeline(config["preprocessing"], sr)
        self.feature_extractor = FeatureExtractor(config) if self.input_mode == "feature" else None

        self.samples: List[Tuple[np.ndarray, int]] = []
        self._build_samples(fit_scaler=fit_scaler, scaler_stats=scaler_stats)

    def _build_samples(self, fit_scaler: bool, scaler_stats: Optional[dict]) -> None:
        """Preprocess files and create windowed samples."""
        for _, row in self.file_df.iterrows():
            signal = load_emg_csv(row["file_path"], self.config["data"]["num_channels"])
            processed = self.preprocessor.transform(
                signal, fit_scaler=fit_scaler, stats=scaler_stats
            )

            for start in range(0, len(processed) - self.window_length + 1, self.stride):
                window = processed[start : start + self.window_length]
                self.samples.append((window, int(row["fatigue_level"])))

        if fit_scaler and self.preprocessor.scaler_stats is not None:
            self.scaler_stats = self.preprocessor.scaler_stats
        elif scaler_stats is not None:
            self.scaler_stats = scaler_stats
        else:
            self.scaler_stats = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        window, label = self.samples[idx]

        if self.input_mode == "feature":
            features = self.feature_extractor.extract(window)
            x = torch.from_numpy(features).float()
        else:
            x = torch.from_numpy(window.T).float()

        y = torch.tensor(label, dtype=torch.long)
        return x, y
