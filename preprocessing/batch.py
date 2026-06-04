"""Batch preprocessing: filter, segment, normalize, and cache windowed samples."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from dataset.loader import load_emg_csv
from dataset.split import WindowSample, WindowSampleWithMeta
from preprocessing.pipeline import PreprocessingPipeline


def _get_window_params(config: dict) -> Tuple[int, int]:
    """Return (window_length, stride) in samples."""
    seg = config["segmentation"]
    sr = config["data"]["sampling_rate"]
    window_length = int(seg["window_length_ms"] * sr / 1000)
    stride = int(window_length * (1 - seg["overlap_ratio"]))
    return window_length, stride


def preprocess_file(
    file_path: str,
    label: int,
    preprocessor: PreprocessingPipeline,
    window_length: int,
    stride: int,
    fit_scaler: bool = False,
    scaler_stats: Optional[dict] = None,
) -> List[Tuple[np.ndarray, int]]:
    """Preprocess a single CSV file and return windowed samples."""
    signal = load_emg_csv(file_path, preprocessor.config.get("num_channels", 8))
    processed = preprocessor.transform(signal, fit_scaler=fit_scaler, stats=scaler_stats)

    samples = []
    for start in range(0, len(processed) - window_length + 1, stride):
        window = processed[start : start + window_length]
        samples.append((window.astype(np.float32), label))
    return samples


def build_window_pool(file_df, config: dict) -> List[WindowSampleWithMeta]:
    """
    Preprocess all files and extract sliding windows (before normalization).

    Returns list of (window, fatigue_level, subject_id).
    """
    sr = config["data"]["sampling_rate"]
    num_channels = config["data"]["num_channels"]
    window_length, stride = _get_window_params(config)

    preproc_cfg = {**config["preprocessing"], "num_channels": num_channels}
    preprocessor = PreprocessingPipeline(preproc_cfg, sr)

    all_samples: List[WindowSampleWithMeta] = []

    for _, row in tqdm(file_df.iterrows(), total=len(file_df), desc="Windowing"):
        signal = load_emg_csv(row["file_path"], num_channels)
        processed = preprocessor.transform_pre_normalize(signal)

        label = int(row["fatigue_level"])
        subject_id = int(row["subject_id"])
        for start in range(0, len(processed) - window_length + 1, stride):
            window = processed[start : start + window_length].astype(np.float32)
            all_samples.append((window, label, subject_id))

    return all_samples


def _normalize_global(
    train_samples: List[WindowSampleWithMeta],
    val_samples: List[WindowSampleWithMeta],
    test_samples: List[WindowSampleWithMeta],
    preprocessor: PreprocessingPipeline,
) -> Tuple[List[WindowSample], List[WindowSample], List[WindowSample], dict]:
    """Fit one global scaler on training windows."""
    train_windows = [s[0] for s in train_samples]
    scaler_stats = preprocessor.fit_scaler_from_windows(train_windows)
    scaler_stats = {"mode": "global", "global": scaler_stats}

    def normalize_split(samples: List[WindowSampleWithMeta]) -> List[WindowSample]:
        if not samples:
            return []
        windows = preprocessor.normalize_windows(
            [s[0] for s in samples], stats=scaler_stats["global"]
        )
        return [(w.astype(np.float32), s[1]) for w, s in zip(windows, samples)]

    return (
        normalize_split(train_samples),
        normalize_split(val_samples),
        normalize_split(test_samples),
        scaler_stats,
    )


def _normalize_by_subject(
    train_samples: List[WindowSampleWithMeta],
    val_samples: List[WindowSampleWithMeta],
    test_samples: List[WindowSampleWithMeta],
    preprocessor: PreprocessingPipeline,
) -> Tuple[List[WindowSample], List[WindowSample], List[WindowSample], dict]:
    """Fit per-subject scalers on training windows; fallback to global for unseen subjects."""
    from collections import defaultdict

    by_subject: dict[int, list] = defaultdict(list)
    for sample in train_samples:
        by_subject[sample[2]].append(sample[0])

    subject_stats: dict[int, dict] = {}
    for subject_id, windows in by_subject.items():
        preprocessor.fit_scaler_from_windows(windows)
        subject_stats[subject_id] = preprocessor.scaler_stats

    global_windows = [s[0] for s in train_samples]
    global_stats = preprocessor.fit_scaler_from_windows(global_windows)

    scaler_stats = {
        "mode": "per_subject",
        "global": global_stats,
        "subjects": {str(k): v for k, v in subject_stats.items()},
    }

    def normalize_one(window: np.ndarray, subject_id: int) -> np.ndarray:
        stats = subject_stats.get(subject_id, global_stats)
        return preprocessor.normalize(window, fit_scaler=False, stats=stats)

    def normalize_split(samples: List[WindowSampleWithMeta]) -> List[WindowSample]:
        if not samples:
            return []
        normalized = [
            (normalize_one(s[0], s[2]).astype(np.float32), s[1]) for s in samples
        ]
        return normalized

    return (
        normalize_split(train_samples),
        normalize_split(val_samples),
        normalize_split(test_samples),
        scaler_stats,
    )


def normalize_sample_splits(
    train_samples: List[WindowSampleWithMeta],
    val_samples: List[WindowSampleWithMeta],
    test_samples: List[WindowSampleWithMeta],
    config: dict,
) -> Tuple[List[WindowSample], List[WindowSample], List[WindowSample], dict]:
    """Normalize splits using global or per-subject scaling."""
    sr = config["data"]["sampling_rate"]
    num_channels = config["data"]["num_channels"]
    preproc_cfg = {**config["preprocessing"], "num_channels": num_channels}
    preprocessor = PreprocessingPipeline(preproc_cfg, sr)

    subj_cfg = config["preprocessing"].get("subject_normalization", {})
    if subj_cfg.get("enabled", False):
        return _normalize_by_subject(
            train_samples, val_samples, test_samples, preprocessor
        )
    return _normalize_global(
        train_samples, val_samples, test_samples, preprocessor
    )


def preprocess_dataframe(
    file_df,
    config: dict,
    fit_scaler: bool = False,
    scaler_stats: Optional[dict] = None,
    desc: str = "Preprocessing",
) -> Tuple[List[Tuple[np.ndarray, int]], Optional[dict], dict]:
    """
    Batch preprocess all files in a dataframe split.

    Pipeline per file:
        bandpass (20-450 Hz) -> notch (50 Hz) -> rectification -> normalization -> sliding window

    Returns:
        samples: list of (window [T, C], label)
        scaler_stats: fitted scaler parameters (only when fit_scaler=True)
        stats: summary statistics dict
    """
    sr = config["data"]["sampling_rate"]
    num_channels = config["data"]["num_channels"]
    window_length, stride = _get_window_params(config)

    preproc_cfg = {**config["preprocessing"], "num_channels": num_channels}
    preprocessor = PreprocessingPipeline(preproc_cfg, sr)

    all_samples: List[Tuple[np.ndarray, int]] = []
    total_raw_samples = 0
    skipped_files = 0

    for _, row in tqdm(file_df.iterrows(), total=len(file_df), desc=desc):
        signal = load_emg_csv(row["file_path"], num_channels)
        total_raw_samples += len(signal)

        processed = preprocessor.transform(
            signal, fit_scaler=fit_scaler, stats=scaler_stats
        )

        n_windows = 0
        for start in range(0, len(processed) - window_length + 1, stride):
            window = processed[start : start + window_length]
            all_samples.append((window.astype(np.float32), int(row["fatigue_level"])))
            n_windows += 1

        if n_windows == 0:
            skipped_files += 1

    out_scaler = preprocessor.scaler_stats if fit_scaler else scaler_stats

    # Summary statistics
    label_counts = {}
    for _, label in all_samples:
        label_counts[label] = label_counts.get(label, 0) + 1

    stats = {
        "num_files": len(file_df),
        "num_windows": len(all_samples),
        "skipped_files": skipped_files,
        "total_raw_samples": total_raw_samples,
        "window_length": window_length,
        "stride": stride,
        "label_distribution": label_counts,
    }

    return all_samples, out_scaler, stats


def save_preprocessed_cache(
    split_name: str,
    samples: List[Tuple[np.ndarray, int]],
    output_dir: Path,
) -> Path:
    """Save preprocessed windows to disk as .npz."""
    cache_dir = output_dir / "preprocessed"
    cache_dir.mkdir(parents=True, exist_ok=True)

    windows = np.stack([s[0] for s in samples]) if samples else np.empty((0,))
    labels = np.array([s[1] for s in samples], dtype=np.int64)

    cache_path = cache_dir / f"{split_name}.npz"
    np.savez_compressed(cache_path, windows=windows, labels=labels)
    return cache_path


def save_scaler_stats(scaler_stats: dict, output_dir: Path) -> Path:
    """Save scaler parameters to JSON."""
    cache_dir = output_dir / "preprocessed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "scaler_stats.json"

    def _serialize_stats(stats: dict) -> dict:
        out = {"method": stats["method"], "scalers": []}
        for ch_stats in stats["scalers"]:
            entry = {}
            for k, v in ch_stats.items():
                if v is not None and hasattr(v, "tolist"):
                    entry[k] = v.tolist()
                elif v is not None and isinstance(v, (list, tuple)):
                    entry[k] = list(v)
                else:
                    entry[k] = v
            out["scalers"].append(entry)
        return out

    if scaler_stats.get("mode") == "per_subject":
        serializable = {
            "mode": "per_subject",
            "global": _serialize_stats(scaler_stats["global"]),
            "subjects": {
                sid: _serialize_stats(st) for sid, st in scaler_stats["subjects"].items()
            },
        }
    else:
        global_stats = scaler_stats.get("global", scaler_stats)
        serializable = {"mode": "global", "global": _serialize_stats(global_stats)}

    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    return path


def load_scaler_stats(output_dir: Path) -> Optional[dict]:
    """Load scaler parameters from JSON."""
    path = output_dir / "preprocessed" / "scaler_stats.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_preprocessing_summary(split_stats: dict) -> None:
    """Print preprocessing summary to console."""
    print(f"      文件数: {split_stats['num_files']}, "
          f"窗口数: {split_stats['num_windows']}, "
          f"跳过: {split_stats['skipped_files']}")
    print(f"      窗口长度: {split_stats['window_length']} 样本, "
          f"步长: {split_stats['stride']} 样本")
    dist = split_stats["label_distribution"]
    if dist:
        dist_str = ", ".join(f"等级{k}={v}" for k, v in sorted(dist.items()))
        print(f"      标签分布: {dist_str}")
