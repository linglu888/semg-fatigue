"""sEMG feature extraction: time, frequency, and time-frequency domains."""

from typing import List

import numpy as np
import pywt
from scipy.fft import rfft, rfftfreq


class FeatureExtractor:
    """Extract and fuse EMG features per channel."""

    def __init__(self, config: dict):
        self.config = config
        feat_cfg = config.get("features", {})
        self.time_features = feat_cfg.get("time_domain", [])
        self.freq_features = feat_cfg.get("freq_domain", [])
        self.tf_features = feat_cfg.get("time_freq", [])
        self.sampling_rate = config["data"]["sampling_rate"]

    def extract(self, window: np.ndarray) -> np.ndarray:
        """
        Extract features from window [window_length, num_channels].

        Returns array [num_features, num_channels].
        """
        num_channels = window.shape[1]
        feature_vectors: List[np.ndarray] = []

        for ch in range(num_channels):
            x = window[:, ch]
            feats: List[float] = []

            for name in self.time_features:
                feats.append(self._time_feature(x, name))
            for name in self.freq_features:
                feats.append(self._freq_feature(x, name))
            for name in self.tf_features:
                feats.append(self._tf_feature(x, name))

            feature_vectors.append(np.array(feats, dtype=np.float32))

        # Stack as [num_features, num_channels]
        stacked = np.stack(feature_vectors, axis=1)
        return stacked

    def _time_feature(self, x: np.ndarray, name: str) -> float:
        """Compute time-domain feature."""
        name = name.upper()
        if name == "RMS":
            return float(np.sqrt(np.mean(x ** 2)))
        if name == "MAV":
            return float(np.mean(np.abs(x)))
        if name == "IEMG":
            return float(np.sum(np.abs(x)))
        if name == "WL":
            return float(np.sum(np.abs(np.diff(x))))
        if name == "ZC":
            threshold = 0.01 * np.max(np.abs(x)) if np.max(np.abs(x)) > 0 else 0.0
            return float(np.sum((x[:-1] * x[1:] < 0) & (np.abs(np.diff(x)) > threshold)))
        if name == "SSC":
            threshold = 0.01 * np.max(np.abs(x)) if np.max(np.abs(x)) > 0 else 0.0
            diff1 = np.diff(x)
            diff2 = diff1[1:]
            diff1 = diff1[:-1]
            return float(np.sum((diff1 * diff2 < 0) & (np.abs(diff1) > threshold) & (np.abs(diff2) > threshold)))
        if name == "VAR":
            return float(np.var(x))
        raise ValueError(f"Unknown time-domain feature: {name}")

    def _freq_feature(self, x: np.ndarray, name: str) -> float:
        """Compute frequency-domain feature."""
        name = name.upper()
        freqs = rfftfreq(len(x), d=1.0 / self.sampling_rate)
        spectrum = np.abs(rfft(x)) ** 2
        total_power = np.sum(spectrum)

        if name == "TOTALPOWER":
            return float(total_power)
        if total_power <= 0:
            return 0.0

        if name == "MNF":
            return float(np.sum(freqs * spectrum) / total_power)
        if name == "MDF":
            cumsum = np.cumsum(spectrum)
            idx = np.searchsorted(cumsum, total_power / 2)
            return float(freqs[min(idx, len(freqs) - 1)])
        if name == "MPF":
            return float(np.sum(freqs * spectrum) / total_power)
        raise ValueError(f"Unknown frequency-domain feature: {name}")

    def _tf_feature(self, x: np.ndarray, name: str) -> float:
        """Compute time-frequency feature."""
        name = name.replace(" ", "").upper()
        if name == "WAVELETENERGY":
            coeffs = pywt.wavedec(x, "db4", level=4)
            energy = sum(np.sum(c ** 2) for c in coeffs)
            return float(energy)
        raise ValueError(f"Unknown time-frequency feature: {name}")
