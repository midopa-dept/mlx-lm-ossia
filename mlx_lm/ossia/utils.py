# Copyright © 2026 midopa-dept

"""QLoRA setup, standard mlx-lm adapter serialization, and model helpers."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .. import utils as _mlx_lm_utils
from ..tuner.trainer import grad_checkpoint
from ..tuner.utils import (
    _is_adapter_param_name,
    _is_lora_adapter,
    linear_to_lora_layers,
)
from ..utils import load, quantize_model

_ADAPTER_LEAF_NAMES = ("lora_a", "lora_b")
_DROPOUT_TYPES = (nn.Dropout, nn.Dropout2d, nn.Dropout3d)


def _dropout_prob(module: Any) -> float:
    if module is None:
        return 0.0
    if hasattr(module, "p"):
        return float(module.p)
    if hasattr(module, "_p_1"):
        return float(1.0 - module._p_1)
    return 0.0


def find_active_dropout_modules(
    model: nn.Module, *, exclude_lora: bool = False
) -> list[tuple[str, float]]:
    """Return sorted ``(module_name, p)`` pairs for all nonzero dropout modules.

    Detects both LoRA adapter dropout and standalone ``nn.Dropout`` /
    ``Dropout2d`` / ``Dropout3d`` layers. Set ``exclude_lora=True`` when LoRA
    adapters are disabled (short-circuited before LoRA dropout).
    """
    lora_prefixes: tuple[str, ...] = ()
    if exclude_lora:
        lora_prefixes = tuple(
            f"{name}." if name else ""
            for name, mod in model.named_modules()
            if _is_lora_adapter(mod)
        )
    found: list[tuple[str, float]] = []
    seen: set[str] = set()
    for name, module in sorted(model.named_modules(), key=lambda kv: kv[0]):
        if _is_lora_adapter(module):
            if exclude_lora:
                continue
            p = _dropout_prob(getattr(module, "dropout", None))
            if p > 0.0 and name not in seen:
                found.append((name, p))
                seen.add(name)
            continue
        if isinstance(module, _DROPOUT_TYPES):
            if exclude_lora and any(
                (not pref or name.startswith(pref)) for pref in lora_prefixes
            ):
                continue
            p = _dropout_prob(module)
            if p > 0.0 and name not in seen:
                parent = name.rsplit(".", 1)[0] if "." in name else ""
                if parent not in seen:
                    found.append((name, p))
                    seen.add(name)
    return found


def has_grad_checkpoint(model: nn.Module) -> bool:
    """Return ``True`` if any module in ``model`` is wrapped by ``grad_checkpoint``."""
    for _, module in model.named_modules():
        if getattr(type(module).__call__, "_grad_checkpointed", False):
            return True
    return False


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


def apply_memory_guard(
    cache_limit_gb: Optional[float] = 1.0,
    wired_limit_mb: Optional[float] = 0,
    *,
    preserve_wired_limit: Optional[bool] = None,
) -> dict[str, Any]:
    """Configure MLX allocator cache and wired-memory limits for unified memory.

    Validates all arguments before mutating any global MLX state, rolls back
    partial changes if a setter fails, and optionally preserves the configured
    wired limit across ``mlx_lm.generate`` / ``BatchGenerator`` calls so
    generation rollouts do not temporarily raise wired memory back to the
    device maximum.

    Args:
        cache_limit_gb: Maximum MLX buffer cache size in decimal GB (``1e9``
            bytes). Pass ``None`` to leave unchanged; ``0`` disables caching.
        wired_limit_mb: Maximum Metal wired memory in decimal MB (``1e6``
            bytes; ``0`` disables explicit wiring). Applied only when the
            active default device is Metal GPU; pass ``None`` to leave
            unchanged.
        preserve_wired_limit: When ``None`` (default), enables preservation
            only if ``wired_limit_mb`` was actually applied on Metal GPU, and
            leaves the existing preservation flag unchanged on cache-only or
            CPU calls. Pass ``True`` or ``False`` to set the flag explicitly.

    Returns:
        Dictionary summarizing the applied settings, which setters ran, and
        previous limits for restoration via ``restore_memory_guard``.
    """
    if cache_limit_gb is not None:
        if (
            isinstance(cache_limit_gb, bool)
            or not isinstance(cache_limit_gb, (int, float))
            or not math.isfinite(float(cache_limit_gb))
        ):
            raise ValueError(
                f"cache_limit_gb must be a finite number >= 0, got {cache_limit_gb!r}"
            )
        if cache_limit_gb < 0:
            raise ValueError(f"cache_limit_gb must be >= 0, got {cache_limit_gb}")
    if wired_limit_mb is not None:
        if (
            isinstance(wired_limit_mb, bool)
            or not isinstance(wired_limit_mb, (int, float))
            or not math.isfinite(float(wired_limit_mb))
        ):
            raise ValueError(
                f"wired_limit_mb must be a finite number >= 0, got {wired_limit_mb!r}"
            )
        if wired_limit_mb < 0:
            raise ValueError(f"wired_limit_mb must be >= 0, got {wired_limit_mb}")
    if preserve_wired_limit is not None and not isinstance(preserve_wired_limit, bool):
        raise ValueError(
            f"preserve_wired_limit must be a bool or None, got {preserve_wired_limit!r}"
        )

    prev_preserve = bool(_mlx_lm_utils._PRESERVE_WIRED_LIMIT)
    applied: dict[str, Any] = {
        "cache_limit_gb": cache_limit_gb,
        "wired_limit_mb": wired_limit_mb,
        "cache_limit_applied": False,
        "wired_limit_applied": False,
        "preserve_wired_limit": prev_preserve,
        "preserve_wired_limit_applied": False,
        "prev_preserve_wired_limit": prev_preserve,
    }

    cache_mutated = False
    prev_cache: Optional[int] = None
    wired_mutated = False
    prev_wired: Optional[int] = None

    try:
        if cache_limit_gb is not None and hasattr(mx, "set_cache_limit"):
            limit_bytes = int(round(float(cache_limit_gb) * 1_000_000_000))
            prev_cache = mx.set_cache_limit(limit_bytes)
            cache_mutated = True
            applied["cache_limit_bytes"] = limit_bytes
            applied["prev_cache_limit_bytes"] = prev_cache
            applied["cache_limit_applied"] = True

        if wired_limit_mb is not None:
            wired_bytes = int(round(float(wired_limit_mb) * 1_000_000))
            if (
                hasattr(mx, "set_wired_limit")
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            ):
                prev_wired = mx.set_wired_limit(wired_bytes)
                wired_mutated = True
                applied["wired_limit_bytes"] = wired_bytes
                applied["prev_wired_limit_bytes"] = prev_wired
                applied["wired_limit_applied"] = True

        if preserve_wired_limit is not None:
            _mlx_lm_utils._PRESERVE_WIRED_LIMIT = preserve_wired_limit
            applied["preserve_wired_limit"] = preserve_wired_limit
            applied["preserve_wired_limit_applied"] = True
        elif wired_mutated:
            _mlx_lm_utils._PRESERVE_WIRED_LIMIT = True
            applied["preserve_wired_limit"] = True
            applied["preserve_wired_limit_applied"] = True
    except Exception:
        if wired_mutated and prev_wired is not None:
            mx.set_wired_limit(prev_wired)
        if cache_mutated and prev_cache is not None:
            mx.set_cache_limit(prev_cache)
        _mlx_lm_utils._PRESERVE_WIRED_LIMIT = prev_preserve
        raise

    return applied


def restore_memory_guard(state: dict[str, Any]) -> None:
    """Restore MLX cache/wired limits and preservation flag from ``apply_memory_guard``."""
    if (
        state.get("preserve_wired_limit_applied")
        and "prev_preserve_wired_limit" in state
    ):
        _mlx_lm_utils._PRESERVE_WIRED_LIMIT = bool(state["prev_preserve_wired_limit"])
    if (
        state.get("wired_limit_applied")
        and "prev_wired_limit_bytes" in state
        and hasattr(mx, "set_wired_limit")
        and mx.metal.is_available()
    ):
        mx.set_wired_limit(int(state["prev_wired_limit_bytes"]))
    if (
        state.get("cache_limit_applied")
        and "prev_cache_limit_bytes" in state
        and hasattr(mx, "set_cache_limit")
    ):
        mx.set_cache_limit(int(state["prev_cache_limit_bytes"]))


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
    tmp_weights: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_path,
            prefix=".adapters.",
            suffix=".tmp.safetensors",
            delete=False,
        ) as tmp:
            tmp_weights = tmp.name
        mx.save_safetensors(tmp_weights, adapter_weights)
        fd = os.open(tmp_weights, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_weights, out_path / "adapters.safetensors")
        tmp_weights = None
    finally:
        if tmp_weights is not None and os.path.exists(tmp_weights):
            os.unlink(tmp_weights)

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

    encoded_cfg = json.dumps(config_payload, indent=2, sort_keys=True) + "\n"
    tmp_cfg: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path,
            prefix=".adapter_config.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_cfg = tmp.name
            tmp.write(encoded_cfg)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_cfg, out_path / "adapter_config.json")
        tmp_cfg = None
    finally:
        if tmp_cfg is not None and os.path.exists(tmp_cfg):
            os.unlink(tmp_cfg)

    return out_path
