"""Device selection utilities for training and inference."""

import torch


def get_device(config: dict) -> torch.device:
    """
    Resolve compute device from config.

    Supported values for training.device:
        - "cuda" / "gpu": use GPU (raises if unavailable)
        - "cuda:0", "cuda:1", ...: specific GPU index
        - "cpu": force CPU
        - "auto": use GPU if available, otherwise CPU
    """
    train_cfg = config.get("training", {})
    device_name = str(train_cfg.get("device", "cuda")).lower()

    if device_name in ("auto",):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device_name in ("cpu",):
        return torch.device("cpu")

    if device_name in ("cuda", "gpu") or device_name.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "配置要求使用 GPU，但当前 PyTorch 未检测到 CUDA。"
                "请安装 CUDA 版 PyTorch，例如："
                "pip install torch --index-url https://download.pytorch.org/whl/cu128"
            )

        if device_name.startswith("cuda:"):
            return torch.device(device_name)

        device_id = train_cfg.get("cuda_device", 0)
        return torch.device(f"cuda:{device_id}")

    return torch.device(device_name)


def use_amp(config: dict, device: torch.device) -> bool:
    """Mixed precision is only enabled on CUDA devices."""
    return device.type == "cuda" and config.get("training", {}).get("mixed_precision", True)


def format_device(device: torch.device) -> str:
    """Human-readable device description."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        return f"GPU ({name}, cuda:{idx})"
    return "CPU"
