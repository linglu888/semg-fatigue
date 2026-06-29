"""Multi sampling-rate configuration utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RateJob = Tuple[int, Dict[str, Any]]


def get_window_length_samples(config: dict) -> int:
    """Return window length in samples for the current config sampling rate."""
    seg = config["segmentation"]
    sr = config["data"]["sampling_rate"]
    return int(seg["window_length_ms"] * sr / 1000)


def _clamp_bandpass_for_sampling_rate(config: dict) -> None:
    """Ensure bandpass highcut stays below Nyquist when bandpass is enabled."""
    preproc = config.get("preprocessing", {})
    bandpass = preproc.get("bandpass", {})
    if not bandpass.get("enabled", False):
        return

    sr = config["data"]["sampling_rate"]
    nyq = 0.5 * sr
    lowcut = bandpass.get("lowcut", 20)
    highcut = bandpass.get("highcut", 495)
    safe_high = max(lowcut + 1.0, nyq * 0.95)
    if highcut >= safe_high:
        bandpass["highcut"] = float(safe_high)


def _scale_augmentation_for_sampling_rate(config: dict, base_sr: int, target_sr: int) -> None:
    """Scale time-domain augmentation to keep similar physical duration."""
    if base_sr == target_sr:
        return

    aug = config.get("training", {}).get("augmentation", {})
    if not aug.get("enabled", False):
        return

    scale = target_sr / base_sr
    if "time_shift_max" in aug:
        aug["time_shift_max"] = max(1, int(round(aug["time_shift_max"] * scale)))


def _resolve_root_dir(base_config: dict, hz: int, entry: Optional[dict]) -> str:
    """Resolve dataset root directory for a sampling rate."""
    if entry and entry.get("root_dir"):
        return str(entry["root_dir"])

    data_cfg = base_config.get("data", {})
    if hz == data_cfg.get("sampling_rate"):
        return str(data_cfg["root_dir"])

    per_rate_roots = base_config.get("sampling_rates", {}).get("root_dirs", {})
    if str(hz) in per_rate_roots:
        return str(per_rate_roots[str(hz)])
    if hz in per_rate_roots:
        return str(per_rate_roots[hz])

    raise ValueError(
        f"No root_dir configured for sampling rate {hz} Hz. "
        f"Add sampling_rates.rates[].root_dir or sampling_rates.root_dirs.{hz}."
    )


def _apply_rate_segmentation(
    config: dict,
    entry: Optional[dict],
    base_config: dict,
) -> None:
    """Apply per-rate window length / overlap overrides."""
    base_seg = base_config.get("segmentation", {})
    seg = config.setdefault("segmentation", copy.deepcopy(base_seg))

    if entry:
        if "window_length_ms" in entry:
            seg["window_length_ms"] = int(entry["window_length_ms"])
        if "overlap_ratio" in entry:
            seg["overlap_ratio"] = float(entry["overlap_ratio"])

    seg.setdefault("window_length_ms", base_seg.get("window_length_ms", 2000))
    seg.setdefault("overlap_ratio", base_seg.get("overlap_ratio", 0.5))


def apply_sampling_rate_config(
    base_config: dict,
    hz: int,
    entry: Optional[dict] = None,
    *,
    isolate_output: bool = True,
) -> dict:
    """
    Build an isolated config for one sampling rate.

    Updates data paths, output paths, augmentation scaling, and bandpass limits.
    When isolate_output is False, paths are left unchanged (backward compatible).
    """
    config = copy.deepcopy(base_config)
    base_sr = base_config.get("data", {}).get("sampling_rate", hz)

    config["data"]["sampling_rate"] = int(hz)
    if entry is not None or isolate_output:
        config["data"]["root_dir"] = _resolve_root_dir(base_config, hz, entry)

    if isolate_output:
        sr_cfg = base_config.get("sampling_rates", {})
        pattern = sr_cfg.get("output_subdir_pattern", "sr_{hz}hz")
        subdir = pattern.format(hz=hz)

        base_output = Path(base_config["paths"]["output_dir"])
        rate_output = base_output / subdir
        base_logs = Path(base_config["paths"]["log_dir"])

        config["paths"]["output_dir"] = str(rate_output)
        config["paths"]["checkpoint_dir"] = str(rate_output / "checkpoints")
        config["paths"]["log_dir"] = str(base_logs / subdir)
        config["paths"]["best_model"] = str(rate_output / "checkpoints" / "best_model.pth")

    config["_sampling_rate_hz"] = int(hz)

    _apply_rate_segmentation(config, entry, base_config)
    _scale_augmentation_for_sampling_rate(config, base_sr, hz)
    _clamp_bandpass_for_sampling_rate(config)
    return config


def list_sampling_rate_configs(
    base_config: dict,
    filter_hz: Optional[int] = None,
) -> List[RateJob]:
    """
    Return (hz, config) jobs to run.

    When sampling_rates.enabled is false, returns a single job using the yaml as-is.
    When enabled, returns one isolated config per configured rate.
    """
    sr_cfg = base_config.get("sampling_rates", {})
    enabled = sr_cfg.get("enabled", False)
    rates = sr_cfg.get("rates", [])

    if filter_hz is not None:
        hz = int(filter_hz)
        entry = next((r for r in rates if int(r["hz"]) == hz), {"hz": hz})
        return [
            (
                hz,
                apply_sampling_rate_config(
                    base_config, hz, entry, isolate_output=True
                ),
            )
        ]

    if not enabled:
        hz = int(base_config["data"]["sampling_rate"])
        return [(hz, copy.deepcopy(base_config))]

    if not rates:
        raise ValueError(
            "sampling_rates.enabled is true but sampling_rates.rates is empty."
        )

    jobs: List[RateJob] = []
    for entry in rates:
        hz = int(entry["hz"])
        jobs.append(
            (hz, apply_sampling_rate_config(base_config, hz, entry, isolate_output=True))
        )
    return jobs


def format_sampling_rate_banner(hz: int, config: dict) -> str:
    """Human-readable summary for console output."""
    window_samples = get_window_length_samples(config)
    seg = config["segmentation"]
    window_ms = seg["window_length_ms"]
    overlap = seg.get("overlap_ratio", 0.5)
    return (
        f"Sampling rate: {hz} Hz | "
        f"window: {window_ms} ms ({window_samples} samples), "
        f"overlap: {overlap * 100:.0f}% | "
        f"data: {config['data']['root_dir']} | "
        f"output: {config['paths']['output_dir']}"
    )
