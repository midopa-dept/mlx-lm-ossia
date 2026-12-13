# Copyright © 2026 midopa-dept

"""Float32 per-token log-probabilities, response-span projection, and ref caching.

Uses ``-mx.fast.cross_entropy(logits, targets)`` directly so MLX never
materializes a full ``[B, L, V]`` float32 ``log_softmax`` tensor. For verified
plain causal LM architectures, ``sequence_logprobs(..., response_span=...)``
projects only the batch completion span through the output head while falling
back to full ``model(inputs)`` on all other architectures.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from ..tuner.utils import _is_adapter_param_name, _is_lora_adapter, disable_adapters
from .utils import _dropout_prob, find_active_dropout_modules

_REF_CACHE_VERSION = 3
_ADAPTER_LEAF_NAMES = ("lora_a", "lora_b")

# Exact allowlisted (module, qualname) classes whose __call__ performs plain
# backbone -> lm_head / tied embed_tokens.as_linear with no logit scaling,
# soft-capping, vocabulary masking, or pre-head multipliers.
_PLAIN_BACKBONE_HEAD_MODELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mlx_lm.models.llama.model", "Model"),
        ("mlx_lm.models.qwen2.model", "Model"),
        ("mlx_lm.models.qwen3.model", "Model"),
        ("mlx_lm.models.qwen3_next.model", "Model"),
    }
)
_PLAIN_NESTED_LM_MODELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mlx_lm.models.qwen3_5.model", "Model"),
    }
)
_PLAIN_EMBEDDING_HEAD_MODELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mlx_lm.models.afm7.model", "Model"),
    }
)


@dataclass(slots=True)
class TokenizedSequence:
    """Single tokenized prompt + completion sequence with boundary metadata."""

    tokens: list[int]
    prompt_len: int

    @property
    def total_len(self) -> int:
        return len(self.tokens)

    @property
    def completion_len(self) -> int:
        return max(0, len(self.tokens) - self.prompt_len)


@dataclass(slots=True)
class PreferencePair:
    """Tokenized preference pair for DPO / SimPO."""

    chosen: TokenizedSequence
    rejected: TokenizedSequence
    ref_chosen_logp: float | None = None
    ref_rejected_logp: float | None = None


def build_response_mask(
    total_len: int,
    prompt_len: int,
    seq_len: int | None = None,
) -> list[float]:
    """Build shifted response mask of length ``(seq_len or total_len) - 1``.

    In causal LM next-token prediction:
      - ``inputs = tokens[:, :-1]``
      - ``targets = tokens[:, 1:]``
    Completion tokens occupy ``tokens[prompt_len : total_len]``, so in ``targets``
    they occupy indices ``[max(0, prompt_len - 1), total_len - 1)``. Scoring the
    first completion token requires at least 1 preceding prompt/BOS token.
    """
    if prompt_len < 0:
        raise ValueError(f"prompt_len must be >= 0, got {prompt_len}")
    if total_len < 0:
        raise ValueError(f"total_len must be >= 0, got {total_len}")
    padded_len = total_len if seq_len is None else seq_len
    if padded_len < 2:
        return []
    target_len = padded_len - 1
    start = max(0, prompt_len - 1)
    end = max(start, min(total_len - 1, target_len))
    mask = [0.0] * target_len
    for idx in range(start, end):
        mask[idx] = 1.0
    return mask


def collate_sequences(
    sequences: Sequence[TokenizedSequence],
    pad_token_id: int = 0,
) -> tuple[mx.array, mx.array]:
    """Right-pad a batch of ``TokenizedSequence`` objects into MLX arrays.

    Right-padding with a valid token ID in ``[0, V)`` preserves exact causal
    logits for all real positions and satisfies ``mx.fast.cross_entropy``'s
    requirement that all target indices lie within ``[0, V)``.

    Returns:
      - ``tokens``: ``[B, T]`` ``mx.int32`` (``T >= 2``)
      - ``response_mask``: ``[B, T - 1]`` ``mx.float32``
    """
    if not sequences:
        raise ValueError("Cannot collate an empty batch of sequences.")
    if pad_token_id < 0:
        raise ValueError(f"pad_token_id must be >= 0, got {pad_token_id}")

    max_len = max(max(seq.total_len for seq in sequences), 2)
    padded_tokens: list[list[int]] = []
    masks: list[list[float]] = []

    for seq in sequences:
        if seq.prompt_len < 0:
            raise ValueError(f"prompt_len must be >= 0, got {seq.prompt_len}")
        toks = list(seq.tokens)
        if len(toks) < max_len:
            toks.extend([pad_token_id] * (max_len - len(toks)))
        padded_tokens.append(toks)
        masks.append(
            build_response_mask(
                total_len=seq.total_len,
                prompt_len=seq.prompt_len,
                seq_len=max_len,
            )
        )

    return (
        mx.array(padded_tokens, dtype=mx.int32),
        mx.array(masks, dtype=mx.float32),
    )


def per_token_logprobs_from_logits(
    logits: mx.array,
    targets: mx.array,
) -> mx.array:
    """Compute float32 per-token log-probs without ``[B, L, V]`` log_softmax.

    Ensures contiguous inputs before calling ``mx.fast.cross_entropy`` (zero-copy
    no-op when already contiguous; prevents Metal VJP view-stride issues on
    non-contiguous slices).

    Args:
        logits: ``[..., V]`` unnormalized model logits.
        targets: ``[...]`` integer class indices in ``[0, V)``.

    Returns:
        ``[...]`` float32 array of ``log P(target | prefix)``.
    """
    return -mx.fast.cross_entropy(
        mx.contiguous(logits), mx.contiguous(targets.astype(mx.int32))
    )


def _safe_masked_targets(
    logits: mx.array, targets: mx.array, active: mx.array
) -> mx.array:
    """Replace inactive target IDs with each position's finite argmax index.

    Prevents Metal ``CrossEntropyVJP`` from forming ``(+inf) - (+inf) = NaN``
    when an inactive (masked-out) position points to a ``-inf``-masked dummy
    vocabulary entry—including all-zero masks, low-ID masking (ID 0 masked),
    and position-dependent vocabulary masks. Zero ``[B, L, V]`` write
    allocations, zero host syncs, and ``mx.compile``-safe.
    """
    targets_i32 = targets.astype(mx.int32)
    fallback_ids = mx.stop_gradient(mx.argmax(logits, axis=-1)).astype(mx.int32)
    return mx.where(active, targets_i32, fallback_ids)


def _is_exact_shipped_class(cls: type, allowed: frozenset[tuple[str, str]]) -> bool:
    cls_key = (cls.__module__, cls.__qualname__)
    if cls_key not in allowed:
        return False
    mod = sys.modules.get(cls.__module__)
    return mod is not None and getattr(mod, cls.__qualname__, None) is cls


def split_backbone_and_head(
    model: nn.Module,
) -> Optional[tuple[Callable[[mx.array], mx.array], Callable[[mx.array], mx.array]]]:
    """Return ``(backbone_fn, head_fn)`` for explicitly allowlisted architectures.

    Uses exact shipped class identity (never subclass, redefined spoof class,
    or structural duck-typing) against verified plain causal LMs whose
    ``__call__`` performs only ``head(backbone(inputs))`` with no logit scaling,
    soft-capping, dummy-vocab masking, pre-head width scaling, or vocab
    sharding. Returns ``None`` for all other models so callers fall back safely
    to full ``model(inputs)``.
    """
    cls = type(model)

    if _is_exact_shipped_class(cls, _PLAIN_BACKBONE_HEAD_MODELS):
        if getattr(model, "sharding_group", None) is not None:
            return None
        backbone = getattr(model, "model", None)
        args = getattr(model, "args", None)
        if backbone is None or args is None:
            return None
        if getattr(args, "tie_word_embeddings", False):
            head_fn = getattr(
                getattr(backbone, "embed_tokens", None), "as_linear", None
            )
        else:
            head_fn = getattr(model, "lm_head", None)
        if callable(backbone) and callable(head_fn):
            return backbone, head_fn
        return None

    if _is_exact_shipped_class(cls, _PLAIN_NESTED_LM_MODELS):
        if getattr(model, "sharding_group", None) is not None:
            return None
        inner = getattr(model, "model", None)
        backbone = getattr(inner, "language_model", None)
        text_args = getattr(getattr(model, "args", None), "text", None)
        if backbone is None or text_args is None:
            return None
        if getattr(text_args, "tie_word_embeddings", False):
            head_fn = getattr(
                getattr(backbone, "embed_tokens", None), "as_linear", None
            )
        else:
            head_fn = getattr(model, "lm_head", None)
        if callable(backbone) and callable(head_fn):
            return backbone, head_fn
        return None

    if _is_exact_shipped_class(cls, _PLAIN_EMBEDDING_HEAD_MODELS):
        backbone = getattr(model, "model", None)
        head_fn = getattr(getattr(backbone, "embedding", None), "as_linear", None)
        if callable(backbone) and callable(head_fn):
            return backbone, head_fn
        return None

    return None


def response_span_from_sequences(
    sequences: Sequence[TokenizedSequence],
) -> tuple[int, int]:
    """Compute tight shifted ``(start, end)`` response span for a collated batch.

    Ignores rows with zero completion tokens so empty completions do not widen
    the projected span unnecessarily.
    """
    if not sequences:
        return (0, 0)
    max_len = max(max(seq.total_len for seq in sequences), 2)
    target_len = max_len - 1
    starts: list[int] = []
    ends: list[int] = []
    for seq in sequences:
        s = max(0, seq.prompt_len - 1)
        e = max(s, min(seq.total_len - 1, target_len))
        if e > s:
            starts.append(s)
            ends.append(e)
    if not starts:
        return (0, 0)
    return (min(starts), max(ends))


def sequence_logprobs(
    model: nn.Module,
    tokens: mx.array,
    response_mask: mx.array,
    *,
    response_span: Optional[tuple[int, int]] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute response-masked float32 per-token, summed, and counted log-probs.

    Args:
        model: Causal LM returning logits of shape ``[B, L, V]``.
        tokens: ``[B, T]`` integer token IDs (``T >= 2``).
        response_mask: ``[B, T - 1]`` binary mask (1.0 on completion tokens, 0.0 else).
        response_span: Optional ``(start, end)`` slice in shifted target coordinates
            ``[0, T - 1]``. When provided and ``split_backbone_and_head(model)``
            returns a verified pair, only ``hidden[:, start:end, :]`` is
            projected through the output head. Falls back cleanly to full
            ``model(inputs)`` on all other architectures.

    Returns:
        ``(masked_token_logps, sum_logps, token_counts)``:
          - ``masked_token_logps``: ``[B, T - 1]`` float32
          - ``sum_logps``: ``[B]`` float32
          - ``token_counts``: ``[B]`` float32
    """
    if tokens.ndim != 2 or int(tokens.shape[0]) < 1 or int(tokens.shape[1]) < 2:
        raise ValueError(
            f"tokens must have shape [B, T] with B >= 1 and T >= 2, "
            f"got {tuple(tokens.shape)}."
        )
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:].astype(mx.int32)
    mask = response_mask.astype(mx.float32)
    seq_len = int(inputs.shape[1])

    if response_span is not None:
        start, end = response_span
        if start < 0 or end < start or end > seq_len:
            raise ValueError(
                f"Invalid response_span={response_span} for target length {seq_len}."
            )
        if start == end:
            batch_size = int(inputs.shape[0])
            return (
                mx.zeros((batch_size, seq_len), dtype=mx.float32),
                mx.zeros((batch_size,), dtype=mx.float32),
                mx.zeros((batch_size,), dtype=mx.float32),
            )

        split = split_backbone_and_head(model)
        if split is not None:
            backbone_fn, head_fn = split
            hidden = backbone_fn(inputs)
            logits_span = head_fn(hidden[:, start:end, :])
        else:
            # Non-allowlisted architecture fallback: full forward, slice span before CE.
            logits_span = model(inputs)[:, start:end, :]

        span_mask = mask[:, start:end]
        active_span = span_mask > 0.0
        safe_span_targets = _safe_masked_targets(
            logits_span, targets[:, start:end], active_span
        )
        span_logps = per_token_logprobs_from_logits(logits_span, safe_span_targets)
        safe_span_mask = mx.where(active_span, span_mask, 0.0)
        masked_span = mx.where(active_span, span_logps, 0.0) * safe_span_mask
        sum_logps = mx.sum(masked_span, axis=-1)
        token_counts = mx.sum(safe_span_mask, axis=-1)
        if start > 0 or end < seq_len:
            masked_logps = mx.pad(masked_span, [(0, 0), (start, seq_len - end)])
        else:
            masked_logps = masked_span
        return masked_logps, sum_logps, token_counts

    logits = model(inputs)
    active = mask > 0.0
    safe_targets = _safe_masked_targets(logits, targets, active)
    token_logps = per_token_logprobs_from_logits(logits, safe_targets)
    safe_mask = mx.where(active, mask, 0.0)
    masked_logps = mx.where(active, token_logps, 0.0) * safe_mask
    sum_logps = mx.sum(masked_logps, axis=-1)
    token_counts = mx.sum(safe_mask, axis=-1)
    return masked_logps, sum_logps, token_counts


def mean_logprobs(sum_logps: mx.array, token_counts: mx.array) -> mx.array:
    """Length-normalized sequence log-probabilities guarded against empty completions."""
    return sum_logps / mx.maximum(token_counts, 1.0)


def _array_content_bytes(arr: mx.array) -> bytes:
    mx.eval(arr)
    view = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    mx.eval(view)
    return np.array(view, copy=False).tobytes()


def _lora_dropout_prob(module: nn.Module) -> float:
    return _dropout_prob(getattr(module, "dropout", None))


def _serialize_config_obj(obj: Any, _seen: Optional[set[int]] = None) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, mx.array):
        return f"mx.array({tuple(obj.shape)},{obj.dtype})"
    if isinstance(obj, nn.Module):
        return f"module({type(obj).__module__}.{type(obj).__qualname__})"
    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return "<cycle>"
    _seen.add(obj_id)
    try:
        if isinstance(obj, (list, tuple)):
            return [_serialize_config_obj(v, _seen) for v in obj]
        if isinstance(obj, dict):
            return {
                str(k): _serialize_config_obj(v, _seen)
                for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            }
        if hasattr(obj, "__dict__"):
            return {
                "__class__": f"{type(obj).__module__}.{type(obj).__qualname__}",
                **{
                    str(k): _serialize_config_obj(v, _seen)
                    for k, v in sorted(vars(obj).items())
                    if not str(k).startswith("_")
                },
            }
        return repr(obj)
    finally:
        _seen.discard(obj_id)


def compute_base_model_digest(model: nn.Module) -> str:
    """Compute a SHA-256 content digest over base configs, modules, quant, and weights."""
    h = hashlib.sha256()
    cls_id = f"{type(model).__module__}.{type(model).__qualname__}"
    h.update(f"base_v{_REF_CACHE_VERSION}|{cls_id}".encode("utf-8"))
    for mod_name, module in sorted(model.named_modules(), key=lambda kv: kv[0]):
        if _is_lora_adapter(module):
            continue
        mod_cls = f"{type(module).__module__}.{type(module).__qualname__}"
        h.update(f"|mod:{mod_name}:{mod_cls}".encode("utf-8"))
        for attr_name in ("args", "config"):
            cfg_obj = getattr(module, attr_name, None)
            if cfg_obj is not None:
                cfg_json = json.dumps(_serialize_config_obj(cfg_obj), sort_keys=True)
                h.update(f"|{mod_name}.{attr_name}:".encode("utf-8"))
                h.update(cfg_json.encode("utf-8"))
        if mod_name in ("", "model", "model.language_model"):
            scalars = {
                k: v
                for k, v in sorted(vars(module).items())
                if not k.startswith("_") and isinstance(v, (bool, int, float, str))
            }
            if scalars:
                h.update(f"|{mod_name}.scalars:".encode("utf-8"))
                h.update(json.dumps(scalars, sort_keys=True).encode("utf-8"))
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            q_bits = getattr(module, "bits", None)
            q_group = getattr(module, "group_size", None)
            q_mode = getattr(module, "mode", None)
            h.update(
                f"|quant:{mod_name}:{type(module).__qualname__}:"
                f"bits={q_bits}:gs={q_group}:mode={q_mode}".encode("utf-8")
            )
    flat_params = sorted(tree_flatten(model.parameters()), key=lambda kv: kv[0])
    for name, arr in flat_params:
        if _is_adapter_param_name(name, _ADAPTER_LEAF_NAMES):
            continue
        h.update(f"|{name}:{tuple(arr.shape)}:{arr.dtype}:".encode("utf-8"))
        h.update(_array_content_bytes(arr))
    return h.hexdigest()


def compute_model_ref_fingerprint(
    model: nn.Module,
    *,
    disable_lora: bool,
    eval_mode: bool = True,
    extra_fingerprint: Optional[str] = None,
) -> str:
    """Build a strong content digest binding base weights, active adapters, and mode.

    Always hashes base model parameter bytes, scoring path, reference mode
    (``disable_lora`` / ``eval_mode``), and—when ``disable_lora=False``—all
    active LoRA tensor bytes, effective ``scale`` values, and dropout rates.
    Any ``extra_fingerprint`` supplied by the caller is combined with (never
    replaces) this digest.
    """
    h = hashlib.sha256()
    uses_split = split_backbone_and_head(model) is not None
    header = json.dumps(
        {
            "version": _REF_CACHE_VERSION,
            "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "base_digest": compute_base_model_digest(model),
            "disable_lora": bool(disable_lora),
            "eval_mode": bool(eval_mode),
            "uses_span_split": bool(uses_split),
            "extra_fingerprint": extra_fingerprint or "",
        },
        sort_keys=True,
    )
    h.update(header.encode("utf-8"))

    if not disable_lora:
        flat_params = sorted(tree_flatten(model.parameters()), key=lambda kv: kv[0])
        for name, arr in flat_params:
            if _is_adapter_param_name(name, _ADAPTER_LEAF_NAMES):
                h.update(
                    f"|lora_param:{name}:{tuple(arr.shape)}:{arr.dtype}:".encode(
                        "utf-8"
                    )
                )
                h.update(_array_content_bytes(arr))
        for mod_name, module in sorted(model.named_modules(), key=lambda kv: kv[0]):
            if _is_lora_adapter(module):
                scale_val = float(getattr(module, "scale", 0.0))
                drop_p = _lora_dropout_prob(module)
                h.update(
                    f"|lora_mod:{mod_name}:{type(module).__qualname__}:"
                    f"scale={scale_val!r}:drop={drop_p!r}".encode("utf-8")
                )

    return h.hexdigest()


def compute_ref_cache_hash(
    pairs: Sequence[PreferencePair],
    *,
    length_normalize: bool = False,
    disable_lora: bool = True,
    pad_token_id: int = 0,
    eval_mode: bool = True,
    model_fingerprint: Optional[str] = None,
) -> str:
    """Compute a deterministic SHA-256 hash over preference pairs and ref settings."""
    h = hashlib.sha256()
    header = json.dumps(
        {
            "version": _REF_CACHE_VERSION,
            "num_pairs": len(pairs),
            "length_normalize": bool(length_normalize),
            "disable_lora": bool(disable_lora),
            "eval_mode": bool(eval_mode),
            "pad_token_id": int(pad_token_id),
            "model_fingerprint": model_fingerprint or "",
        },
        sort_keys=True,
    )
    h.update(header.encode("utf-8"))
    for p in pairs:
        rec = json.dumps(
            [
                p.chosen.prompt_len,
                p.chosen.tokens,
                p.rejected.prompt_len,
                p.rejected.tokens,
            ],
            separators=(",", ":"),
        )
        h.update(b"\n")
        h.update(rec.encode("utf-8"))
    return h.hexdigest()


def _ref_payload_digest(entries: Sequence[Sequence[float]]) -> str:
    canonical = json.dumps(
        [[float(rc), float(rr)] for rc, rr in entries],
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_strict_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def save_ref_logprobs_cache(
    cache_path: str | Path,
    ref_logps: Sequence[tuple[float, float]],
    *,
    cache_hash: str,
    length_normalize: bool = False,
    disable_lora: bool = True,
    eval_mode: bool = True,
) -> Path:
    """Atomically persist hash- and payload-digest-verified ref logprobs to JSON."""
    entries: list[list[float]] = []
    for idx, (rc, rr) in enumerate(ref_logps):
        if not (_is_strict_finite_number(rc) and _is_strict_finite_number(rr)):
            raise ValueError(
                f"Refusing to cache non-finite reference logprob at index {idx}: "
                f"({rc!r}, {rr!r})."
            )
        entries.append([float(rc), float(rr)])

    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _REF_CACHE_VERSION,
        "cache_hash": cache_hash,
        "payload_sha256": _ref_payload_digest(entries),
        "num_pairs": len(entries),
        "length_normalize": bool(length_normalize),
        "disable_lora": bool(disable_lora),
        "eval_mode": bool(eval_mode),
        "ref_logprobs": entries,
    }
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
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
            tmp.write(encoded)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def load_ref_logprobs_cache(
    cache_path: str | Path,
    *,
    expected_hash: str,
    expected_count: int,
    expected_length_normalize: Optional[bool] = None,
    expected_disable_lora: Optional[bool] = None,
    expected_eval_mode: Optional[bool] = None,
    strict: bool = True,
) -> Optional[list[tuple[float, float]]]:
    """Load and strictly verify cached reference log-probabilities.

    Verifies JSON object structure, schema version, ``cache_hash``, metadata
    consistency, finite strict numeric types (rejecting booleans and strings),
    and ``payload_sha256``. Raises ``ValueError`` on mismatch/corruption when
    ``strict=True``; returns ``None`` when ``strict=False``. Never swallows
    filesystem ``OSError`` failures.
    """
    path = Path(cache_path)
    if not path.is_file():
        return None

    def _mismatch(msg: str) -> Optional[list[tuple[float, float]]]:
        if strict:
            raise ValueError(f"Invalid ref logprob cache '{path}': {msg}")
        return None

    with open(path, "r", encoding="utf-8") as f:
        try:
            payload = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            return _mismatch(f"malformed or unreadable JSON ({exc})")

    if not isinstance(payload, dict):
        return _mismatch(f"expected JSON object, got {type(payload).__name__}")
    if payload.get("version") != _REF_CACHE_VERSION:
        return _mismatch(f"unsupported version {payload.get('version')!r}")
    if payload.get("cache_hash") != expected_hash:
        return _mismatch(
            f"hash mismatch (expected {expected_hash[:12]}, "
            f"got {str(payload.get('cache_hash'))[:12]})"
        )
    if payload.get("num_pairs") != expected_count:
        return _mismatch(
            f"header num_pairs mismatch (expected {expected_count}, "
            f"got {payload.get('num_pairs')!r})"
        )
    if expected_length_normalize is not None and payload.get(
        "length_normalize"
    ) is not bool(expected_length_normalize):
        return _mismatch("length_normalize metadata mismatch")
    if expected_disable_lora is not None and payload.get("disable_lora") is not bool(
        expected_disable_lora
    ):
        return _mismatch("disable_lora metadata mismatch")
    if expected_eval_mode is not None and payload.get("eval_mode") is not bool(
        expected_eval_mode
    ):
        return _mismatch("eval_mode metadata mismatch")

    entries = payload.get("ref_logprobs")
    if not isinstance(entries, list) or len(entries) != expected_count:
        return _mismatch(
            f"pair count mismatch (expected {expected_count}, "
            f"got {len(entries) if isinstance(entries, list) else type(entries).__name__})"
        )

    out: list[tuple[float, float]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, list) or len(item) != 2:
            return _mismatch(f"malformed entry at index {idx}")
        if not (
            _is_strict_finite_number(item[0]) and _is_strict_finite_number(item[1])
        ):
            return _mismatch(f"invalid or non-finite numeric entry at index {idx}")
        out.append((float(item[0]), float(item[1])))

    stored_digest = payload.get("payload_sha256")
    computed_digest = _ref_payload_digest(out)
    if not isinstance(stored_digest, str) or stored_digest != computed_digest:
        return _mismatch("payload_sha256 mismatch (corrupted or modified scores)")

    return out


def precompute_ref_logprobs(
    model: nn.Module,
    pairs: Sequence[PreferencePair],
    *,
    batch_size: int = 1,
    pad_token_id: int = 0,
    disable_lora: bool = True,
    length_normalize: bool = False,
    cache_path: Optional[str | Path] = None,
    model_fingerprint: Optional[str] = None,
    recompute_on_mismatch: bool = False,
    eval_mode: bool = True,
) -> list[tuple[float, float]]:
    """Precompute scalar ``(ref_chosen_logp, ref_rejected_logp)`` for offline DPO.

    Runs once before training in no-grad mode, eliminating reference-model
    memory overhead during training and halving per-step forward compute. Set
    ``disable_lora=False`` when an already-loaded SFT adapter serves as ``pi_ref``.

    When ``cache_path`` is provided, checks for a version-3 hash- and
    payload-digest-verified cache bound to base config/quantization/weights,
    active adapters, scales, mode, and tokenized pairs before running forward
    passes. Refuses to cache stochastic passes (``eval_mode=False`` with any
    active dropout module).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    cache_hash: Optional[str] = None
    if cache_path is not None:
        if not eval_mode:
            active_dropouts = find_active_dropout_modules(
                model, exclude_lora=disable_lora
            )
            if active_dropouts:
                mod_name, prob = active_dropouts[0]
                raise ValueError(
                    f"Cannot cache ref logprobs deterministically with "
                    f"eval_mode=False and nonzero dropout ({prob:.3g}) on '{mod_name}'."
                )
        fp = compute_model_ref_fingerprint(
            model,
            disable_lora=disable_lora,
            eval_mode=eval_mode,
            extra_fingerprint=model_fingerprint,
        )
        cache_hash = compute_ref_cache_hash(
            pairs,
            length_normalize=length_normalize,
            disable_lora=disable_lora,
            pad_token_id=pad_token_id,
            eval_mode=eval_mode,
            model_fingerprint=fp,
        )
        cached = load_ref_logprobs_cache(
            cache_path,
            expected_hash=cache_hash,
            expected_count=len(pairs),
            expected_length_normalize=length_normalize,
            expected_disable_lora=disable_lora,
            expected_eval_mode=eval_mode,
            strict=not recompute_on_mismatch,
        )
        if cached is not None:
            return cached

    was_training = model.training
    if eval_mode:
        model.eval()
    else:
        model.train()
    results: list[tuple[float, float]] = []

    def _run() -> None:
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            chosen_seqs = [p.chosen for p in chunk]
            chosen_toks, chosen_mask = collate_sequences(
                chosen_seqs, pad_token_id=pad_token_id
            )
            _, c_sum, c_cnt = sequence_logprobs(
                model,
                chosen_toks,
                chosen_mask,
                response_span=response_span_from_sequences(chosen_seqs),
            )
            c_val = mean_logprobs(c_sum, c_cnt) if length_normalize else c_sum
            mx.eval(c_val)
            c_list = [float(x) for x in c_val.tolist()]

            rej_seqs = [p.rejected for p in chunk]
            rej_toks, rej_mask = collate_sequences(rej_seqs, pad_token_id=pad_token_id)
            _, r_sum, r_cnt = sequence_logprobs(
                model,
                rej_toks,
                rej_mask,
                response_span=response_span_from_sequences(rej_seqs),
            )
            r_val = mean_logprobs(r_sum, r_cnt) if length_normalize else r_sum
            mx.eval(r_val)
            r_list = [float(x) for x in r_val.tolist()]

            for offset, (cl, rl) in enumerate(zip(c_list, r_list)):
                if not (math.isfinite(cl) and math.isfinite(rl)):
                    raise ValueError(
                        f"Non-finite reference logprob computed at pair "
                        f"{start + offset}: chosen={cl!r}, rejected={rl!r}."
                    )
                results.append((cl, rl))
            mx.clear_cache()

    try:
        if disable_lora:
            with disable_adapters(model):
                _run()
        else:
            _run()
    finally:
        model.train(was_training)
        mx.clear_cache()

    if cache_path is not None and cache_hash is not None:
        save_ref_logprobs_cache(
            cache_path,
            results,
            cache_hash=cache_hash,
            length_normalize=length_normalize,
            disable_lora=disable_lora,
            eval_mode=eval_mode,
        )

    return results


def attach_ref_logprobs(
    pairs: Iterable[PreferencePair],
    ref_logps: Sequence[tuple[float, float]],
) -> list[PreferencePair]:
    """Return new ``PreferencePair`` instances populated with precomputed ref logps."""
    pair_list = list(pairs)
    if len(pair_list) != len(ref_logps):
        raise ValueError(
            f"Length mismatch: {len(pair_list)} pairs vs {len(ref_logps)} ref_logps."
        )
    out: list[PreferencePair] = []
    for idx, (p, (rc, rr)) in enumerate(zip(pair_list, ref_logps)):
        frc, frr = float(rc), float(rr)
        if not (math.isfinite(frc) and math.isfinite(frr)):
            raise ValueError(
                f"Non-finite reference logprob at index {idx}: ({rc!r}, {rr!r})."
            )
        out.append(
            PreferencePair(
                chosen=p.chosen,
                rejected=p.rejected,
                ref_chosen_logp=frc,
                ref_rejected_logp=frr,
            )
        )
    return out
