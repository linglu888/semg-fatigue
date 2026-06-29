"""Configuration loader."""

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def deep_copy_config(config: dict) -> dict:
    """Return a deep copy of a config dict."""
    return copy.deepcopy(config)
