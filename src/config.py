"""Model and training configuration presets for GPT-2 from scratch."""

from __future__ import annotations

import copy
import sys
from typing import Any

GPT_CONFIG_124M: dict[str, Any] = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.15,
    "qkv_bias": False,
    "tie_weights": True,
}

GPT_CONFIG_FAST: dict[str, Any] = {
    "vocab_size": 50257,
    "context_length": 128,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "tie_weights": True,
}

TRAIN_CONFIG: dict[str, Any] = {
    "seed": 123,
    "train_ratio": 0.9,
    "batch_size": 8,
    "num_epochs": 10,
    "stride": 256,
    "peak_lr": 4e-4,
    "min_lr": 4e-5,
    "initial_lr": 1e-5,
    "warmup_frac": 0.05,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "eval_freq": 200,
    "eval_iter": 5,
    "patience": 0,
    "start_context": "I am hungry ",
    "use_amp": True,
}

_MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "124m": GPT_CONFIG_124M,
    "fast": GPT_CONFIG_FAST,
}

GPT2_SIZES: dict[str, dict[str, int]] = {
    "small": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "medium": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
}

FINETUNE_CONFIG: dict[str, Any] = {
    "seed": 123,
    "epochs": 2,
    "batch_size": 8,
    "grad_accum": 1,
    "lr": 5e-5,
    "min_lr": 5e-6,
    "weight_decay": 0.1,
    "warmup_frac": 0.05,
    "grad_clip": 1.0,
    "max_length": 512,
    "eval_freq": 20,
    "eval_iter": 5,
    "mask_instruction": True,
    "split": (0.85, 0.10, 0.05),
}


def get_config(name: str) -> dict[str, Any]:
    """Return a validated deep copy of the requested model configuration."""
    key = name.lower().strip()
    if key not in _MODEL_CONFIGS:
        valid = ", ".join(sorted(_MODEL_CONFIGS))
        raise ValueError(f"Unknown model config '{name}'. Valid options: {valid}")
    cfg = copy.deepcopy(_MODEL_CONFIGS[key])
    if cfg["emb_dim"] % cfg["n_heads"] != 0:
        raise ValueError(
            f"emb_dim ({cfg['emb_dim']}) must be divisible by n_heads ({cfg['n_heads']})"
        )
    return cfg


def get_pretrained_config(size: str, context_length: int = 1024) -> dict[str, Any]:
    """Return a config matching OpenAI's pretrained GPT-2 weights (qkv_bias=True)."""
    key = size.lower().strip()
    if key not in GPT2_SIZES:
        valid = ", ".join(sorted(GPT2_SIZES))
        raise ValueError(f"Unknown GPT-2 size '{size}'. Valid options: {valid}")
    if context_length <= 0 or context_length > 1024:
        raise ValueError(
            f"context_length must be in [1, 1024] for pretrained GPT-2, got {context_length}"
        )
    spec = GPT2_SIZES[key]
    return {
        "vocab_size": 50257,
        "context_length": context_length,
        "emb_dim": spec["emb_dim"],
        "n_heads": spec["n_heads"],
        "n_layers": spec["n_layers"],
        "drop_rate": 0.0,
        "qkv_bias": True,
        "tie_weights": True,
    }


def default_num_workers() -> int:
    """Return 0 on Windows (multiprocessing DataLoader safety) and 2 elsewhere."""
    return 0 if sys.platform.startswith("win") else 2
