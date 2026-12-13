# Copyright © 2026 midopa-dept

"""Shared resumable training checkpoint save/load utilities for mlx_lm.ossia."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from ..tuner.utils import _is_adapter_param_name, load_adapter_weights
from .utils import LoRAConfig

_ADAPTER_LEAF_NAMES = ("lora_a", "lora_b")
_CHECKPOINT_VERSION = 1


@dataclass(slots=True)
class CheckpointState:
    """Serializable progress state for resumable training."""

    algorithm: str
    step: int
    epoch: int
    sample_index: int
    total_tokens: int = 0
    done: bool = False
    seed: int = 42
    has_optimizer_state: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)


def _atomic_save_safetensors(path: Path, tensors: dict[str, mx.array]) -> None:
    tmp_path = path.with_name(f".{path.stem}.tmp.safetensors")
    mx.save_safetensors(str(tmp_path), tensors)
    os.replace(tmp_path, path)


def _assert_all_finite(tensors: dict[str, mx.array], label: str) -> None:
    for name, arr in tensors.items():
        if mx.issubdtype(arr.dtype, mx.floating):
            if not bool(mx.all(mx.isfinite(arr)).item()):
                raise ValueError(
                    f"Refusing to save checkpoint: non-finite {label} tensor '{name}'."
                )


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    state: CheckpointState,
    *,
    lora_config: Optional[LoRAConfig] = None,
) -> Path:
    """Atomically save LoRA weights, optimizer state, and training progress.

    Writes:
      - ``adapters.safetensors`` (standard ``mlx_lm`` LoRA tensors, including
        indexed ``FusedLoRALinear`` keys)
      - ``adapter_config.json`` (when ``lora_config`` is provided)
      - ``optimizer.safetensors`` (when ``optimizer.state`` is non-empty)
      - ``trainer_state.json`` (step, epoch, sample_index, done, seed, metadata)
    """
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_weights = {
        name: tensor
        for name, tensor in tree_flatten(model.parameters())
        if _is_adapter_param_name(name, _ADAPTER_LEAF_NAMES)
    }
    if not adapter_weights:
        raise ValueError("No LoRA adapter weights ('lora_a'/'lora_b') found in model.")

    mx.eval(adapter_weights)
    _assert_all_finite(adapter_weights, "adapter")
    _atomic_save_safetensors(out_dir / "adapters.safetensors", adapter_weights)

    if lora_config is not None:
        config_payload = {
            "fine_tune_type": "lora",
            "num_layers": lora_config.num_layers,
            "lora_parameters": lora_config.to_mlx_lm_dict(),
        }
        _atomic_write_json(out_dir / "adapter_config.json", config_payload)

    opt_flat = dict(tree_flatten(optimizer.state))
    has_opt_state = len(opt_flat) > 0
    if has_opt_state:
        mx.eval(opt_flat)
        _assert_all_finite(opt_flat, "optimizer")
        _atomic_save_safetensors(out_dir / "optimizer.safetensors", opt_flat)

    state_payload = asdict(state)
    state_payload["has_optimizer_state"] = has_opt_state
    state_payload["version"] = _CHECKPOINT_VERSION
    _atomic_write_json(out_dir / "trainer_state.json", state_payload)

    return out_dir


def load_checkpoint(
    checkpoint_dir: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    *,
    expected_algorithm: Optional[str] = None,
) -> CheckpointState:
    """Restore LoRA adapter weights, optimizer state, and progress from disk.

    Raises:
        FileNotFoundError: If required checkpoint files are missing.
        ValueError: If checkpoint version, algorithm, or tensor shapes mismatch.
    """
    ckpt_dir = Path(checkpoint_dir)
    state_path = ckpt_dir / "trainer_state.json"
    adapters_path = ckpt_dir / "adapters.safetensors"
    if not state_path.is_file():
        raise FileNotFoundError(f"Checkpoint state not found: {state_path}")
    if not adapters_path.is_file():
        raise FileNotFoundError(f"Checkpoint adapters not found: {adapters_path}")

    with open(state_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    version = raw.get("version")
    if version != _CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version {version!r} in {state_path} "
            f"(expected {_CHECKPOINT_VERSION})."
        )

    algo = str(raw["algorithm"])
    if expected_algorithm is not None and algo != expected_algorithm:
        raise ValueError(
            f"Checkpoint algorithm mismatch: expected '{expected_algorithm}', "
            f"found '{algo}' in {state_path}."
        )

    load_adapter_weights(model, path=adapters_path, fine_tune_type="lora")

    has_opt_state = bool(raw.get("has_optimizer_state", False))
    opt_path = ckpt_dir / "optimizer.safetensors"
    if has_opt_state:
        if not opt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint references optimizer state not found at {opt_path}"
            )
        opt_tensors = mx.load(str(opt_path))
        optimizer.init(model.trainable_parameters())
        optimizer.state = tree_unflatten(list(opt_tensors.items()))
        mx.eval(model.trainable_parameters(), optimizer.state)
    else:
        mx.eval(model.trainable_parameters())

    return CheckpointState(
        algorithm=algo,
        step=int(raw["step"]),
        epoch=int(raw["epoch"]),
        sample_index=int(raw["sample_index"]),
        total_tokens=int(raw.get("total_tokens", 0)),
        done=bool(raw.get("done", False)),
        seed=int(raw.get("seed", 42)),
        has_optimizer_state=has_opt_state,
        extra=dict(raw.get("extra", {})),
    )
