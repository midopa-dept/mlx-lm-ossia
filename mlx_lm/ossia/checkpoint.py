# Copyright © 2026 midopa-dept

"""Shared immutable-generation resumable checkpoints for mlx_lm.ossia."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from ..tuner.utils import _is_adapter_param_name, _is_lora_adapter
from .utils import LoRAConfig

_ADAPTER_LEAF_NAMES = ("lora_a", "lora_b")
_CHECKPOINT_VERSION = 2
_LATEST_FILENAME = "LATEST"
_STATE_FILENAME = "state.json"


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
    generation: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


def capture_mlx_rng_state() -> list[int]:
    """Capture MLX global PRNG state as two uint32 integers ``[hi, lo]``."""
    st = mx.array(mx.random.state[0])
    mx.eval(st)
    return [int(st[0].item()), int(st[1].item())]


def _validate_mlx_rng_state(state: Any) -> tuple[int, int]:
    if not isinstance(state, (list, tuple)) or len(state) != 2:
        raise ValueError(f"Invalid MLX RNG state: {state!r}")
    hi, lo = state[0], state[1]
    if (
        isinstance(hi, bool)
        or isinstance(lo, bool)
        or not (isinstance(hi, int) and isinstance(lo, int))
    ):
        raise ValueError(f"Invalid MLX RNG state element types: {state!r}")
    if not (0 <= hi < (1 << 32) and 0 <= lo < (1 << 32)):
        raise ValueError(f"MLX RNG state out of uint32 range: {state!r}")
    return hi, lo


def restore_mlx_rng_state(state: Sequence[int]) -> None:
    """Restore MLX global PRNG state captured by ``capture_mlx_rng_state``."""
    hi, lo = _validate_mlx_rng_state(state)
    mx.random.seed((hi << 32) | lo)


def _lora_dropout_prob(module: nn.Module) -> float:
    dropout = getattr(module, "dropout", None)
    if dropout is None:
        return 0.0
    if hasattr(dropout, "p"):
        return float(dropout.p)
    if hasattr(dropout, "_p_1"):
        return float(1.0 - dropout._p_1)
    return 0.0


def compute_lora_topology(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Return a deterministic description of attached LoRA modules and scales."""
    topology: dict[str, dict[str, Any]] = {}
    for mod_name, module in sorted(model.named_modules(), key=lambda kv: kv[0]):
        if not _is_lora_adapter(module):
            continue
        lora_a = getattr(module, "lora_a", None)
        if isinstance(lora_a, list):
            shapes = [list(a.shape) for a in lora_a]
        elif lora_a is not None:
            shapes = [list(lora_a.shape)]
        else:
            shapes = []
        topology[mod_name] = {
            "class": f"{type(module).__module__}.{type(module).__qualname__}",
            "scale": float(getattr(module, "scale", 0.0)),
            "dropout": _lora_dropout_prob(module),
            "lora_a_shapes": shapes,
        }
    return topology


def _optimizer_class_id(optimizer: optim.Optimizer) -> str:
    return f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_json_fsync(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())


def _atomic_replace_text(path: Path, text: str) -> None:
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_name = tmp.name
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
        _fsync_dir(path.parent)
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _assert_all_finite(tensors: dict[str, mx.array], label: str) -> None:
    for name, arr in tensors.items():
        if mx.issubdtype(arr.dtype, mx.floating):
            if not bool(mx.all(mx.isfinite(arr)).item()):
                raise ValueError(f"Non-finite {label} tensor '{name}' detected.")


def _tensor_manifest(tensors: dict[str, mx.array]) -> dict[str, dict[str, Any]]:
    return {
        name: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        for name, arr in sorted(tensors.items())
    }


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return value


def _validate_generation_name(gen_name: Any) -> str:
    if (
        not isinstance(gen_name, str)
        or not gen_name
        or "/" in gen_name
        or "\\" in gen_name
        or gen_name in (".", "..")
        or Path(gen_name).name != gen_name
    ):
        raise ValueError(f"Invalid checkpoint generation name: {gen_name!r}")
    return gen_name


def _resolve_generation_dir(
    checkpoint_dir: str | Path,
) -> tuple[Path, str, dict[str, Any]]:
    """Resolve and verify the active generation directory and its ``state.json``."""
    root = Path(checkpoint_dir)
    latest_path = root / _LATEST_FILENAME
    direct_state_path = root / _STATE_FILENAME

    latest_step: Optional[int] = None
    if latest_path.exists() or latest_path.is_symlink():
        if latest_path.is_symlink() or not latest_path.is_file():
            raise ValueError(
                f"Invalid checkpoint pointer (must be a regular file): {latest_path}"
            )
        with open(latest_path, "r", encoding="utf-8") as f:
            try:
                latest_raw = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Malformed checkpoint pointer JSON in {latest_path}: {exc}"
                ) from exc
        if not isinstance(latest_raw, dict):
            raise ValueError(
                f"Checkpoint pointer in {latest_path} must be a JSON object."
            )
        if latest_raw.get("version") != _CHECKPOINT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint pointer version {latest_raw.get('version')!r} "
                f"in {latest_path} (expected {_CHECKPOINT_VERSION})."
            )
        latest_step = _validate_nonneg_int(latest_raw.get("step"), "LATEST.step")
        gen_name = _validate_generation_name(latest_raw.get("generation"))
        gen_dir = root / gen_name
        if gen_dir.is_symlink() or not gen_dir.is_dir():
            raise FileNotFoundError(
                f"Checkpoint generation directory not found: {gen_dir}"
            )
        if gen_dir.resolve().parent != root.resolve():
            raise ValueError(
                f"Checkpoint generation escapes checkpoint root: {gen_dir}"
            )
        state_path = gen_dir / _STATE_FILENAME
        if state_path.is_symlink() or not state_path.is_file():
            raise FileNotFoundError(f"Checkpoint state not found: {state_path}")
        expected_state_sha = latest_raw.get("state_sha256")
        if (
            not isinstance(expected_state_sha, str)
            or _sha256_file(state_path) != expected_state_sha
        ):
            raise ValueError(
                f"Checkpoint state digest mismatch for generation '{gen_name}' in {root}."
            )
    elif direct_state_path.exists() or direct_state_path.is_symlink():
        if direct_state_path.is_symlink() or not direct_state_path.is_file():
            raise ValueError(f"Invalid checkpoint state file: {direct_state_path}")
        gen_dir = root
        gen_name = root.name
        state_path = direct_state_path
    else:
        raise FileNotFoundError(
            f"No checkpoint pointer ({latest_path}) or state ({direct_state_path}) found."
        )

    with open(state_path, "r", encoding="utf-8") as f:
        try:
            raw = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError(
                f"Malformed checkpoint state JSON in {state_path}: {exc}"
            ) from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Checkpoint state in {state_path} must be a JSON object.")
    if raw.get("version") != _CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version {raw.get('version')!r} in {state_path} "
            f"(expected {_CHECKPOINT_VERSION})."
        )
    if raw.get("generation") != gen_name:
        raise ValueError(
            f"Checkpoint state generation mismatch: expected '{gen_name}', "
            f"got {raw.get('generation')!r}."
        )
    if latest_step is not None and raw.get("step") != latest_step:
        raise ValueError(
            f"Checkpoint pointer step ({latest_step}) != state step ({raw.get('step')!r})."
        )
    return gen_dir, gen_name, raw


def _parse_checkpoint_state(raw: dict[str, Any], gen_name: str) -> CheckpointState:
    algo = raw.get("algorithm")
    if not isinstance(algo, str) or not algo:
        raise ValueError(f"Invalid checkpoint algorithm: {algo!r}")
    step = _validate_nonneg_int(raw.get("step"), "step")
    epoch = _validate_nonneg_int(raw.get("epoch"), "epoch")
    sample_index = _validate_nonneg_int(raw.get("sample_index"), "sample_index")
    total_tokens = _validate_nonneg_int(raw.get("total_tokens", 0), "total_tokens")
    done = raw.get("done", False)
    if not isinstance(done, bool):
        raise ValueError(f"Invalid checkpoint 'done' flag: {done!r}")
    seed = raw.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Invalid checkpoint 'seed': {seed!r}")
    has_opt = raw.get("has_optimizer_state", False)
    if not isinstance(has_opt, bool):
        raise ValueError(f"Invalid checkpoint 'has_optimizer_state': {has_opt!r}")
    extra = raw.get("extra", {})
    if not isinstance(extra, dict):
        raise ValueError(f"Invalid checkpoint 'extra': {type(extra).__name__}")
    return CheckpointState(
        algorithm=algo,
        step=step,
        epoch=epoch,
        sample_index=sample_index,
        total_tokens=total_tokens,
        done=done,
        seed=seed,
        has_optimizer_state=has_opt,
        generation=gen_name,
        extra=dict(extra),
    )


def peek_checkpoint(checkpoint_dir: str | Path) -> CheckpointState:
    """Inspect and verify active checkpoint metadata without mutating live state."""
    _, gen_name, raw = _resolve_generation_dir(checkpoint_dir)
    return _parse_checkpoint_state(raw, gen_name)


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    state: CheckpointState,
    *,
    lora_config: Optional[LoRAConfig] = None,
    base_model_digest: Optional[str] = None,
    dataset_digest: Optional[str] = None,
    ref_digest: Optional[str] = None,
    train_config: Optional[dict[str, Any]] = None,
) -> Path:
    """Atomically save a new immutable checkpoint generation and swap ``LATEST``.

    Validates all adapter weights, optimizer tensors, and step consistency
    BEFORE writing anything to disk. Stages files into a fresh private
    generation directory (``gen-<step>-<id>/``), fsyncs all payloads, and
    atomically replaces ``LATEST`` so prior generations remain intact if a
    save is interrupted at any point.
    """
    _validate_nonneg_int(state.step, "step")
    _validate_nonneg_int(state.epoch, "epoch")
    _validate_nonneg_int(state.sample_index, "sample_index")
    _validate_nonneg_int(state.total_tokens, "total_tokens")

    adapter_weights = {
        name: tensor
        for name, tensor in tree_flatten(model.parameters())
        if _is_adapter_param_name(name, _ADAPTER_LEAF_NAMES)
    }
    if not adapter_weights:
        raise ValueError("No LoRA adapter weights ('lora_a'/'lora_b') found in model.")

    # Validate ALL adapter and optimizer tensors BEFORE touching the filesystem.
    mx.eval(adapter_weights)
    _assert_all_finite(adapter_weights, "adapter")

    opt_initialized = bool(getattr(optimizer, "_initialized", False))
    opt_flat = dict(tree_flatten(optimizer.state)) if opt_initialized else {}
    has_opt_state = opt_initialized and len(opt_flat) > 0
    if state.step > 0 and not has_opt_state:
        raise ValueError(
            f"Refusing to save incomplete post-update checkpoint at step {state.step}: "
            "optimizer state is uninitialized or empty."
        )

    opt_step = 0
    if has_opt_state:
        expected_opt = _expected_optimizer_schema(model, optimizer)
        if set(opt_flat.keys()) != set(expected_opt.keys()):
            raise ValueError(
                "Refusing to save checkpoint: optimizer state keys do not match "
                "trainable model parameters."
            )
        for name, expected_arr in expected_opt.items():
            arr = opt_flat[name]
            if tuple(arr.shape) != tuple(expected_arr.shape):
                raise ValueError(
                    f"Refusing to save checkpoint: optimizer tensor '{name}' shape "
                    f"mismatch (expected {tuple(expected_arr.shape)}, got {tuple(arr.shape)})."
                )
            if arr.dtype != expected_arr.dtype:
                raise ValueError(
                    f"Refusing to save checkpoint: optimizer tensor '{name}' dtype "
                    f"mismatch (expected {expected_arr.dtype}, got {arr.dtype})."
                )
        mx.eval(opt_flat)
        _assert_all_finite(opt_flat, "optimizer")
        if "step" not in opt_flat:
            raise ValueError(
                "Refusing to save checkpoint: optimizer state is missing 'step'."
            )
        opt_step = int(opt_flat["step"].item())
        if opt_step != state.step:
            raise ValueError(
                f"Refusing to save checkpoint: optimizer step ({opt_step}) != "
                f"trainer step ({state.step})."
            )
    elif isinstance(optimizer.state, dict) and "step" in optimizer.state:
        raw_step_arr = optimizer.state["step"]
        mx.eval(raw_step_arr)
        if tuple(raw_step_arr.shape) != () or raw_step_arr.dtype != mx.uint64:
            raise ValueError(
                "Refusing to save checkpoint: optimizer 'step' must have shape () "
                f"and dtype uint64, got shape={tuple(raw_step_arr.shape)}, "
                f"dtype={raw_step_arr.dtype}."
            )
        raw_step = int(raw_step_arr.item())
        if raw_step != state.step:
            raise ValueError(
                f"Refusing to save checkpoint: uninitialized optimizer step "
                f"({raw_step}) != trainer step ({state.step})."
            )

    mlx_rng_state = capture_mlx_rng_state()
    lora_topology = compute_lora_topology(model)
    lora_cfg_dict = (
        {
            "fine_tune_type": "lora",
            "num_layers": lora_config.num_layers,
            "lora_parameters": lora_config.to_mlx_lm_dict(),
        }
        if lora_config is not None
        else None
    )

    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_name = f"gen-{state.step:08d}-{uuid.uuid4().hex[:12]}"
    gen_dir = out_dir / gen_name
    os.mkdir(gen_dir, mode=0o700)

    files_manifest: dict[str, dict[str, Any]] = {}

    adapters_path = gen_dir / "adapters.safetensors"
    mx.save_safetensors(str(adapters_path), adapter_weights)
    _fsync_file(adapters_path)
    files_manifest["adapters.safetensors"] = {
        "sha256": _sha256_file(adapters_path),
        "bytes": adapters_path.stat().st_size,
    }

    if lora_cfg_dict is not None:
        cfg_path = gen_dir / "adapter_config.json"
        _write_json_fsync(cfg_path, lora_cfg_dict)
        files_manifest["adapter_config.json"] = {
            "sha256": _sha256_file(cfg_path),
            "bytes": cfg_path.stat().st_size,
        }

    if has_opt_state:
        opt_path = gen_dir / "optimizer.safetensors"
        mx.save_safetensors(str(opt_path), opt_flat)
        _fsync_file(opt_path)
        files_manifest["optimizer.safetensors"] = {
            "sha256": _sha256_file(opt_path),
            "bytes": opt_path.stat().st_size,
        }

    state_payload = asdict(state)
    state_payload["generation"] = gen_name
    state_payload["has_optimizer_state"] = has_opt_state
    state_payload["version"] = _CHECKPOINT_VERSION
    state_payload["optimizer_class"] = _optimizer_class_id(optimizer)
    state_payload["optimizer_step"] = opt_step
    state_payload["mlx_rng_state"] = mlx_rng_state
    state_payload["base_model_digest"] = base_model_digest
    state_payload["dataset_digest"] = dataset_digest
    state_payload["ref_digest"] = ref_digest
    state_payload["train_config"] = train_config
    state_payload["lora_topology"] = lora_topology
    state_payload["lora_config"] = lora_cfg_dict
    state_payload["adapter_keys"] = _tensor_manifest(adapter_weights)
    state_payload["optimizer_keys"] = (
        _tensor_manifest(opt_flat) if has_opt_state else {}
    )
    state_payload["files"] = files_manifest

    state_path = gen_dir / _STATE_FILENAME
    _write_json_fsync(state_path, state_payload)
    _fsync_dir(gen_dir)

    latest_payload = {
        "version": _CHECKPOINT_VERSION,
        "generation": gen_name,
        "step": state.step,
        "state_sha256": _sha256_file(state_path),
    }
    _atomic_replace_text(
        out_dir / _LATEST_FILENAME,
        json.dumps(latest_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    state.generation = gen_name
    return gen_dir


def _verify_file_entry(
    gen_dir: Path, filename: str, files_manifest: dict[str, Any]
) -> Path:
    entry = files_manifest.get(filename)
    if not isinstance(entry, dict):
        raise ValueError(f"Checkpoint manifest missing entry for '{filename}'.")
    expected_sha = entry.get("sha256")
    expected_bytes = entry.get("bytes")
    if not isinstance(expected_sha, str) or not isinstance(expected_bytes, int):
        raise ValueError(f"Malformed manifest entry for '{filename}'.")
    file_path = gen_dir / filename
    if file_path.is_symlink() or not file_path.is_file():
        raise FileNotFoundError(f"Checkpoint file missing or invalid: {file_path}")
    actual_bytes = file_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Checkpoint file '{filename}' size mismatch: expected {expected_bytes}, "
            f"got {actual_bytes}."
        )
    actual_sha = _sha256_file(file_path)
    if actual_sha != expected_sha:
        raise ValueError(f"Checkpoint file '{filename}' SHA-256 mismatch.")
    return file_path


def _expected_optimizer_schema(
    model: nn.Module, optimizer: optim.Optimizer
) -> dict[str, mx.array]:
    prev_state = optimizer._state
    prev_initialized = bool(getattr(optimizer, "_initialized", False))
    # Derive required top-level scalar schema independently of live
    # optimizer._state so missing or corrupted keys (e.g. popped
    # 'learning_rate' or wrong 'step' dtype) can never weaken validation.
    fresh_scalars: dict[str, mx.array] = {
        "step": mx.array(0, dtype=mx.uint64),
        "learning_rate": mx.array(0.0, dtype=mx.float32),
    }
    for sched_name in getattr(optimizer, "_schedulers", {}):
        fresh_scalars[sched_name] = mx.array(0.0, dtype=mx.float32)
    optimizer._state = fresh_scalars
    optimizer._initialized = False
    try:
        optimizer.init(model.trainable_parameters())
        schema = dict(tree_flatten(optimizer._state))
    finally:
        optimizer._state = prev_state
        optimizer._initialized = prev_initialized
    return schema


def load_checkpoint(
    checkpoint_dir: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    *,
    expected_algorithm: Optional[str] = None,
    expected_base_model_digest: Optional[str] = None,
    expected_dataset_digest: Optional[str] = None,
    expected_ref_digest: Optional[str] = None,
    expected_train_config: Optional[dict[str, Any]] = None,
    expected_lora_config: Optional[LoRAConfig] = None,
    expected_num_pairs: Optional[int] = None,
    restore_rng: bool = True,
) -> CheckpointState:
    """Strictly verify and atomically restore a checkpoint generation.

    Validates pointer, file SHA-256 digests, metadata digests, LoRA topology,
    exact adapter and optimizer key sets, shapes, dtypes, finiteness, and
    optimizer step BEFORE mutating ``model``, ``optimizer``, or MLX RNG state.
    """
    gen_dir, gen_name, raw = _resolve_generation_dir(checkpoint_dir)
    ckpt_state = _parse_checkpoint_state(raw, gen_name)

    if expected_algorithm is not None and ckpt_state.algorithm != expected_algorithm:
        raise ValueError(
            f"Checkpoint algorithm mismatch: expected '{expected_algorithm}', "
            f"found '{ckpt_state.algorithm}'."
        )
    if expected_num_pairs is not None:
        if expected_num_pairs < 1:
            raise ValueError(
                f"expected_num_pairs must be >= 1, got {expected_num_pairs}"
            )
        if ckpt_state.sample_index >= expected_num_pairs:
            raise ValueError(
                f"Checkpoint sample_index ({ckpt_state.sample_index}) out of bounds "
                f"for dataset size {expected_num_pairs}."
            )

    if (
        expected_base_model_digest is not None
        and raw.get("base_model_digest") != expected_base_model_digest
    ):
        raise ValueError(
            "Checkpoint base_model_digest mismatch (base weights/config changed)."
        )
    if (
        expected_dataset_digest is not None
        and raw.get("dataset_digest") != expected_dataset_digest
    ):
        raise ValueError(
            "Checkpoint dataset_digest mismatch (dataset contents or ordering changed)."
        )
    if expected_ref_digest is not None and raw.get("ref_digest") != expected_ref_digest:
        raise ValueError("Checkpoint ref_digest mismatch (reference logprobs changed).")
    if expected_train_config is not None:
        saved_cfg = raw.get("train_config")
        if saved_cfg != expected_train_config:
            raise ValueError(
                f"Checkpoint train_config mismatch: saved={saved_cfg!r}, "
                f"current={expected_train_config!r}."
            )
    if expected_lora_config is not None:
        expected_lora_dict = {
            "fine_tune_type": "lora",
            "num_layers": expected_lora_config.num_layers,
            "lora_parameters": expected_lora_config.to_mlx_lm_dict(),
        }
        saved_lora = raw.get("lora_config")
        if saved_lora is not None and saved_lora != expected_lora_dict:
            raise ValueError(
                f"Checkpoint lora_config mismatch: saved={saved_lora!r}, "
                f"current={expected_lora_dict!r}."
            )

    saved_topology = raw.get("lora_topology")
    live_topology = compute_lora_topology(model)
    if saved_topology != live_topology:
        raise ValueError(
            "Checkpoint LoRA topology/scale/dropout mismatch against live model."
        )

    expected_opt_cls = _optimizer_class_id(optimizer)
    if raw.get("optimizer_class") != expected_opt_cls:
        raise ValueError(
            f"Checkpoint optimizer class mismatch: expected '{expected_opt_cls}', "
            f"found {raw.get('optimizer_class')!r}."
        )

    if ckpt_state.step > 0 and not ckpt_state.has_optimizer_state:
        raise ValueError(
            f"Incomplete post-update checkpoint at step {ckpt_state.step}: "
            "missing optimizer state."
        )

    rng_state = raw.get("mlx_rng_state")
    if restore_rng and rng_state is not None:
        _validate_mlx_rng_state(rng_state)

    files_manifest = raw.get("files")
    if not isinstance(files_manifest, dict):
        raise ValueError("Checkpoint state is missing 'files' manifest.")

    adapters_path = _verify_file_entry(gen_dir, "adapters.safetensors", files_manifest)
    if "adapter_config.json" in files_manifest:
        _verify_file_entry(gen_dir, "adapter_config.json", files_manifest)

    opt_path: Optional[Path] = None
    if ckpt_state.has_optimizer_state:
        opt_path = _verify_file_entry(gen_dir, "optimizer.safetensors", files_manifest)

    # Load and strictly validate ALL adapter tensors before touching live model.
    live_adapters = {
        name: tensor
        for name, tensor in tree_flatten(model.parameters())
        if _is_adapter_param_name(name, _ADAPTER_LEAF_NAMES)
    }
    loaded_adapters = mx.load(str(adapters_path))
    manifest_adapter_keys = raw.get("adapter_keys")
    if not isinstance(manifest_adapter_keys, dict):
        raise ValueError("Checkpoint state missing 'adapter_keys' manifest.")
    if set(loaded_adapters.keys()) != set(manifest_adapter_keys.keys()):
        raise ValueError("Loaded adapter keys do not match checkpoint manifest.")
    if set(loaded_adapters.keys()) != set(live_adapters.keys()):
        missing = sorted(set(live_adapters.keys()) - set(loaded_adapters.keys()))
        extra = sorted(set(loaded_adapters.keys()) - set(live_adapters.keys()))
        raise ValueError(
            f"Checkpoint adapter key mismatch (missing={missing[:5]}, extra={extra[:5]})."
        )
    for name, expected_arr in live_adapters.items():
        arr = loaded_adapters[name]
        if tuple(arr.shape) != tuple(expected_arr.shape):
            raise ValueError(
                f"Adapter tensor '{name}' shape mismatch: expected "
                f"{tuple(expected_arr.shape)}, got {tuple(arr.shape)}."
            )
        if arr.dtype != expected_arr.dtype:
            raise ValueError(
                f"Adapter tensor '{name}' dtype mismatch: expected "
                f"{expected_arr.dtype}, got {arr.dtype}."
            )
    mx.eval(loaded_adapters)
    _assert_all_finite(loaded_adapters, "adapter")

    # Load and strictly validate ALL optimizer tensors before touching live optimizer.
    loaded_opt: Optional[dict[str, mx.array]] = None
    if ckpt_state.has_optimizer_state:
        assert opt_path is not None
        expected_opt = _expected_optimizer_schema(model, optimizer)
        loaded_opt = mx.load(str(opt_path))
        manifest_opt_keys = raw.get("optimizer_keys")
        if not isinstance(manifest_opt_keys, dict):
            raise ValueError("Checkpoint state missing 'optimizer_keys' manifest.")
        if set(loaded_opt.keys()) != set(manifest_opt_keys.keys()):
            raise ValueError("Loaded optimizer keys do not match checkpoint manifest.")
        if set(loaded_opt.keys()) != set(expected_opt.keys()):
            missing = sorted(set(expected_opt.keys()) - set(loaded_opt.keys()))
            extra = sorted(set(loaded_opt.keys()) - set(expected_opt.keys()))
            raise ValueError(
                f"Checkpoint optimizer key mismatch (missing={missing[:5]}, extra={extra[:5]})."
            )
        for name, expected_arr in expected_opt.items():
            arr = loaded_opt[name]
            if tuple(arr.shape) != tuple(expected_arr.shape):
                raise ValueError(
                    f"Optimizer tensor '{name}' shape mismatch: expected "
                    f"{tuple(expected_arr.shape)}, got {tuple(arr.shape)}."
                )
            if arr.dtype != expected_arr.dtype:
                raise ValueError(
                    f"Optimizer tensor '{name}' dtype mismatch: expected "
                    f"{expected_arr.dtype}, got {arr.dtype}."
                )
        mx.eval(loaded_opt)
        _assert_all_finite(loaded_opt, "optimizer")
        if "step" not in loaded_opt:
            raise ValueError("Checkpoint optimizer state is missing 'step'.")
        loaded_opt_step = int(loaded_opt["step"].item())
        if loaded_opt_step != ckpt_state.step:
            raise ValueError(
                f"Checkpoint optimizer step ({loaded_opt_step}) != "
                f"trainer step ({ckpt_state.step})."
            )

    # All validations passed — apply atomically to live model, optimizer, and RNG.
    model.update(tree_unflatten(list(loaded_adapters.items())), strict=False)
    if loaded_opt is not None:
        optimizer.state = tree_unflatten(list(loaded_opt.items()))
        optimizer.init(model.trainable_parameters())
        mx.eval(model.trainable_parameters(), optimizer.state)
    else:
        # Reset optimizer state on a step-0 snapshot so stale moments never survive.
        reset_scalars = {
            k: v
            for k, v in optimizer.state.items()
            if isinstance(v, mx.array) and k != "step"
        }
        reset_scalars["step"] = mx.array(0, dtype=mx.uint64)
        optimizer.state = reset_scalars
        mx.eval(model.trainable_parameters(), optimizer.state)

    if restore_rng and rng_state is not None:
        restore_mlx_rng_state(rng_state)

    return ckpt_state
