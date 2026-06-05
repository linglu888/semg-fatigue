"""Model registry for multi-model comparison experiments."""

from typing import Callable, Dict

import torch.nn as nn

from model import CNNLSTMAttention, build_model
from models.cnn1d import CNN1D
from models.cnn_gru import CNNGRU
from models.cnn_lstm import CNNLSTM
from models.cnn_transformer import CNNTransformer
from models.inception_time import InceptionTimeModel
from models.tcn import TCNModel

PROPOSED_MODEL_NAME = "Proposed CNN-LSTM-CBAM"

MODEL_REGISTRY: Dict[str, Callable[[dict, dict], nn.Module]] = {
    "1D-CNN": CNN1D,
    "CNN-LSTM": CNNLSTM,
    "CNN-GRU": CNNGRU,
    "TCN": TCNModel,
    "InceptionTime": InceptionTimeModel,
    "CNN-Transformer": CNNTransformer,
}


def _build_proposed_model(config: dict, model_cfg: dict) -> CNNLSTMAttention:
    """Build the existing Proposed CNN-LSTM-CBAM without altering its config."""
    if not model_cfg.get("use_existing_config", True):
        raise ValueError(
            f"{PROPOSED_MODEL_NAME} must use use_existing_config: true "
            "to preserve the tuned hyperparameters in config.model."
        )
    return build_model(config)


def get_model_config(config: dict, model_name: str) -> dict:
    """Resolve per-model config from models_config section."""
    models_config = config.get("models_config", {})
    if model_name not in models_config:
        raise KeyError(
            f"Model '{model_name}' not found in models_config. "
            f"Available: {list(models_config.keys())}"
        )
    return models_config[model_name]


def build_comparison_model(config: dict, model_name: str) -> nn.Module:
    """Build a model by name for comparison experiments."""
    if model_name == PROPOSED_MODEL_NAME:
        model_cfg = get_model_config(config, model_name)
        return _build_proposed_model(config, model_cfg)

    if model_name not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys()) + [PROPOSED_MODEL_NAME]
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {available}"
        )

    model_cfg = get_model_config(config, model_name)
    model_cls = MODEL_REGISTRY[model_name]
    return model_cls(config, model_cfg)


def list_comparison_models(config: dict) -> list:
    """Return the list of models to train from experiment config."""
    exp_cfg = config.get("experiment", {})
    if exp_cfg.get("run_all_models", False):
        return exp_cfg.get(
            "models",
            list(MODEL_REGISTRY.keys()) + [PROPOSED_MODEL_NAME],
        )
    models = exp_cfg.get("models")
    if not models:
        raise ValueError(
            "experiment.models must be set when run_all_models is false."
        )
    return models
