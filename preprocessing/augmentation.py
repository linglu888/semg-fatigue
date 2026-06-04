"""Data augmentation for sEMG windows."""

from typing import Optional

import numpy as np


class SEMGAugmentation:
    """Apply random augmentations to a window [T, C]."""

    def __init__(self, config: dict, seed: Optional[int] = None):
        self.cfg = config
        self.rng = np.random.default_rng(seed)

    @property
    def enabled(self) -> bool:
        return self.cfg.get("enabled", False)

    def __call__(self, window: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return window

        x = window.copy()

        noise_std = self.cfg.get("noise_std", 0.05)
        if noise_std > 0:
            x += self.rng.normal(0, noise_std, x.shape).astype(np.float32)

        scale_range = self.cfg.get("scale_range", [0.9, 1.1])
        if scale_range:
            scale = self.rng.uniform(scale_range[0], scale_range[1])
            x *= scale

        shift_max = int(self.cfg.get("time_shift_max", 0))
        if shift_max > 0:
            shift = int(self.rng.integers(-shift_max, shift_max + 1))
            x = np.roll(x, shift, axis=0)

        ch_drop_prob = self.cfg.get("channel_drop_prob", 0.0)
        if ch_drop_prob > 0:
            for ch in range(x.shape[1]):
                if self.rng.random() < ch_drop_prob:
                    x[:, ch] = 0.0

        return x.astype(np.float32)
