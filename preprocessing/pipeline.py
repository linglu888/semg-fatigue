"""Signal preprocessing pipeline for sEMG."""

from typing import List, Optional

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


class PreprocessingPipeline:
    """Complete sEMG preprocessing: outlier removal, bandpass, notch, rectification, normalization."""

    def __init__(self, config: dict, sampling_rate: int = 1000):
        self.config = config
        self.sampling_rate = sampling_rate
        self.scaler_stats: Optional[dict] = None

    def remove_outliers(self, signal: np.ndarray) -> np.ndarray:
        """Remove raw-sensor outliers beyond ±n_std standard deviations (per channel)."""
        cfg = self.config.get("outlier_removal", {})
        if not cfg.get("enabled", True):
            return signal

        n_std = cfg.get("n_std", 3.0)
        cleaned = signal.astype(np.float64, copy=True)

        for ch in range(cleaned.shape[1]):
            col = cleaned[:, ch]
            mean = np.mean(col)
            std = np.std(col)
            if std == 0:
                continue

            lower, upper = mean - n_std * std, mean + n_std * std
            outlier_mask = (col < lower) | (col > upper)
            if not np.any(outlier_mask):
                continue

            col[outlier_mask] = np.nan
            valid = ~np.isnan(col)
            if not np.any(valid):
                continue

            indices = np.arange(len(col))
            col[:] = np.interp(indices, indices[valid], col[valid])

        return cleaned.astype(np.float32)

    def bandpass_filter(self, signal: np.ndarray) -> np.ndarray:
        """Butterworth bandpass filter (20-450 Hz)."""
        cfg = self.config.get("bandpass", {})
        if not cfg.get("enabled", True):
            return signal

        low = cfg["lowcut"]
        high = cfg["highcut"]
        order = cfg["order"]
        nyq = 0.5 * self.sampling_rate
        b, a = butter(order, [low / nyq, high / nyq], btype="band")
        return filtfilt(b, a, signal, axis=0)

    def notch_filter(self, signal: np.ndarray) -> np.ndarray:
        """Notch filter for powerline interference (50/60 Hz)."""
        cfg = self.config.get("notch", {})
        if not cfg.get("enabled", True):
            return signal

        freq = cfg["freq"]
        q = cfg["quality"]
        w0 = freq / (0.5 * self.sampling_rate)
        b, a = iirnotch(w0, q)
        filtered = filtfilt(b, a, signal, axis=0)

        optional_freq = cfg.get("optional_freq")
        if optional_freq and optional_freq != freq:
            w0_opt = optional_freq / (0.5 * self.sampling_rate)
            b2, a2 = iirnotch(w0_opt, q)
            filtered = filtfilt(b2, a2, filtered, axis=0)

        return filtered

    def rectify(self, signal: np.ndarray) -> np.ndarray:
        """Full-wave rectification."""
        if self.config.get("rectification", True):
            return np.abs(signal)
        return signal

    def normalize(
        self,
        signal: np.ndarray,
        fit_scaler: bool = False,
        stats: Optional[dict] = None,
    ) -> np.ndarray:
        """Normalize signal per channel."""
        method = self.config.get("normalization", "zscore").lower()
        normalized = np.zeros_like(signal, dtype=np.float32)

        if method == "zscore":
            scaler_cls = StandardScaler
        elif method == "minmax":
            scaler_cls = MinMaxScaler
        elif method == "robust":
            scaler_cls = RobustScaler
        else:
            raise ValueError(f"Unknown normalization method: {method}")

        if fit_scaler:
            self.scaler_stats = {"method": method, "scalers": []}
            for ch in range(signal.shape[1]):
                scaler = scaler_cls()
                normalized[:, ch] = scaler.fit_transform(signal[:, ch].reshape(-1, 1)).ravel()
                self.scaler_stats["scalers"].append(
                    {
                        "mean_": getattr(scaler, "mean_", None),
                        "scale_": getattr(scaler, "scale_", None),
                        "min_": getattr(scaler, "min_", None),
                        "max_": getattr(scaler, "data_max_", None),
                        "center_": getattr(scaler, "center_", None),
                    }
                )
        elif stats is not None:
            for ch in range(signal.shape[1]):
                scaler = scaler_cls()
                ch_stats = stats["scalers"][ch]
                if method == "zscore":
                    scaler.mean_ = ch_stats["mean_"]
                    scaler.scale_ = ch_stats["scale_"]
                    scaler.var_ = scaler.scale_ ** 2
                elif method == "minmax":
                    scaler.min_ = ch_stats["min_"]
                    scaler.scale_ = ch_stats["scale_"]
                    scaler.data_min_ = ch_stats["min_"]
                    scaler.data_max_ = ch_stats["max_"]
                elif method == "robust":
                    scaler.center_ = ch_stats["center_"]
                    scaler.scale_ = ch_stats["scale_"]
                normalized[:, ch] = scaler.transform(signal[:, ch].reshape(-1, 1)).ravel()
        else:
            normalized = signal.astype(np.float32)

        return normalized.astype(np.float32)

    def transform_pre_normalize(self, signal: np.ndarray) -> np.ndarray:
        """Apply outlier removal, filtering, and rectification (no normalization)."""
        x = self.remove_outliers(signal)
        x = self.bandpass_filter(x)
        x = self.notch_filter(x)
        x = self.rectify(x)
        return x

    def fit_scaler_from_windows(self, windows: List[np.ndarray]) -> dict:
        """Fit normalization parameters from training windows."""
        if not windows:
            raise ValueError("Cannot fit scaler on empty window list")
        stacked = np.concatenate(windows, axis=0)
        self.normalize(stacked, fit_scaler=True)
        return self.scaler_stats

    def normalize_windows(
        self,
        windows: List[np.ndarray],
        stats: Optional[dict] = None,
    ) -> List[np.ndarray]:
        """Apply fitted normalization to a list of windows."""
        normalized = []
        for window in windows:
            normalized.append(
                self.normalize(window, fit_scaler=False, stats=stats or self.scaler_stats)
            )
        return normalized

    def transform(
        self,
        signal: np.ndarray,
        fit_scaler: bool = False,
        stats: Optional[dict] = None,
    ) -> np.ndarray:
        """Apply full preprocessing pipeline."""
        x = self.transform_pre_normalize(signal)
        x = self.normalize(x, fit_scaler=fit_scaler, stats=stats)
        return x
