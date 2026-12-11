# Copyright © 2026 midopa-dept

"""QLoRA setup, standard mlx-lm adapter serialization, and model helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ..tuner.trainer import grad_checkpoint
from ..tuner.utils import _is_adapter_param_name, linear_to_lora_layers
from ..utils import load, quantize_model

_ADAPTER_LEAF_NAMES = ("lora_a", "lora_b")


def sanitize_model_path(model_path: str | Path) -> str:
    """Strip local directory prefixes while preserving Hugging Face repo IDs."""
    raw = str(model_path).strip()
    if not raw:
        return raw
    p = Path(raw)
    if (
        p.is_absolute()
        or raw.startswith(("~", "./", "../", ".\\", "..\\"))
        or "\\" in raw
        or p.exists()
    ):
        return p.name
    return raw


@dataclass(slots=True)
class LoRAConfig:
    """Configuration for LoRA layers attached to a base model.

    ``scale=2.0`` is a conservative default for preference optimization and RL
    post-training compared to the higher scale commonly used in SFT.
    """

    rank: int = 16
    scale: float = 2.0
    dropout: float = 0.0
    num_layers: int = -1
    keys: Optional[list[str]] = None

    def to_mlx_lm_dict(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "rank": self.rank,
            "scale": self.scale,
            "dropout": self.dropout,
        }
        if self.keys is not None:
            cfg["keys"] = list(self.keys)
        return cfg


def load_quantized_model(
    model_path: str | Path,
    *,
    bits: Optional[int] = 4,
    group_size: int = 64,
    mode: str = "affine",
    lazy: bool = True,
    adapter_path: Optional[str | Path] = None,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load an ``mlx_lm`` model and optionally quantize it in-memory.

    Never writes to the model directory. When ``bits`` is set and the loaded
    model is not already quantized, applies ``quantize_model`` in-memory and
    evaluates + clears the MLX cache so full-precision buffers are freed.
    """
    model, tokenizer, config = load(
        str(model_path),
        adapter_path=str(adapter_path) if adapter_path is not None else None,
        lazy=lazy,
        return_config=True,
    )
    if bits is not None and "quantization" not in config:
        model, config = quantize_model(
            model,
            config,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
    mx.eval(model.parameters())
    mx.clear_cache()
    return model, tokenizer, config


def apply_lora(model: nn.Module, config: Optional[LoRAConfig] = None) -> nn.Module:
    """Freeze base parameters and attach LoRA adapters via ``linear_to_lora_layers``."""
    cfg = config if config is not None else LoRAConfig()
    model.freeze()
    linear_to_lora_layers(
        model,
        num_layers=cfg.num_layers,
        config=cfg.to_mlx_lm_dict(),
        use_dora=False,
    )
    trainable = dict(tree_flatten(model.trainable_parameters()))
    if not trainable:
        raise ValueError(
            "apply_lora produced 0 trainable parameters; check num_layers and keys."
        )
    mx.eval(model.trainable_parameters())
    return model


def enable_grad_checkpoint(model: nn.Module) -> None:
    """Enable cache-aware gradient checkpointing on all layers of ``model``."""
    layers = getattr(model, "layers", None)
    if layers is None:
        raise AttributeError(
            f"Model of type {type(model).__name__} has no '.layers' attribute."
        )
    for layer in layers:
        grad_checkpoint(layer)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(trainable_params, total_params)`` element counts."""
    total = sum(v.size for _, v in tree_flatten(model.parameters()))
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    return trainable, total


def save_adapter(
    model: nn.Module,
    output_dir: str | Path,
    lora_config: LoRAConfig,
    *,
    extra_config: Optional[dict[str, Any]] = None,
) -> Path:
    """Save LoRA weights and config in standard ``mlx_lm`` adapter format.

    Produces ``adapters.safetensors`` and ``adapter_config.json`` directly
    compatible with ``mlx_lm.load(..., adapter_path=...)``,
    ``mlx_lm.tuner.utils.load_adapters``, ``mlx_lm.generate``, and ``mlx_lm.fuse``.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    adapter_weights = {
        name: tensor
        for name, tensor in tree_flatten(model.parameters())
        if _is_adapter_param_name(name, _ADAPTER_LEAF_NAMES)
    }
    if not adapter_weights:
        raise ValueError("No LoRA adapter weights ('lora_a'/'lora_b') found in model.")

    mx.eval(adapter_weights)
    mx.save_safetensors(str(out_path / "adapters.safetensors"), adapter_weights)

    config_payload: dict[str, Any] = {
        "fine_tune_type": "lora",
        "num_layers": lora_config.num_layers,
        "lora_parameters": lora_config.to_mlx_lm_dict(),
    }
    if extra_config:
        for k, v in extra_config.items():
            if k not in config_payload:
                if k == "model_path" and isinstance(v, (str, Path)):
                    sanitized = sanitize_model_path(v)
                    if sanitized:
                        config_payload[k] = sanitized
                else:
                    config_payload[k] = v

    with open(out_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, sort_keys=True)

    return out_path
