# Copyright © 2026 midopa-dept

"""Exact float32 per-token log-probabilities via fused Metal cross-entropy.

Uses ``-mx.fast.cross_entropy(logits, targets)`` directly so MLX never
materializes a full ``[B, L, V]`` float32 ``log_softmax`` tensor.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from ..tuner.utils import _is_adapter_param_name, disable_adapters

_REF_CACHE_VERSION = 1
_ADAPTER_LEAF_NAMES = ("lora_a", "lora_b")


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
    they occupy indices ``[prompt_len - 1, total_len - 1)``.
    """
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
    """Compute exact float32 per-token log-probs without ``[B, L, V]`` log_softmax.

    Args:
        logits: ``[..., V]`` unnormalized model logits.
        targets: ``[...]`` integer class indices in ``[0, V)``.

    Returns:
        ``[...]`` float32 array of ``log P(target | prefix)``.
    """
    return -mx.fast.cross_entropy(logits, targets.astype(mx.int32))


def _has_custom_logit_postproc(model: nn.Module, backbone: nn.Module) -> bool:
    if getattr(model, "sharding_group", None) is not None:
        return True
    if getattr(model, "final_logit_softcapping", None) is not None:
        return True
    for obj in (
        getattr(model, "args", None),
        getattr(getattr(model, "args", None), "text", None),
        getattr(backbone, "args", None),
    ):
        if obj is None:
            continue
        if getattr(obj, "final_logit_softcapping", None) is not None:
            return True
        if getattr(obj, "logit_scale", None) is not None:
            return True
    return False


def split_backbone_and_head(
    model: nn.Module,
) -> Optional[tuple[Callable[[mx.array], mx.array], Callable[[mx.array], mx.array]]]:
    """Return ``(backbone_fn, head_fn)`` for response-span-only vocab projection.

    Handles standard ``mlx_lm`` causal LMs (``model.model`` + ``model.lm_head``
    or tied ``embed_tokens.as_linear`` / ``embedding.as_linear``) as well as
    nested text wrappers (``model.model.language_model``). Returns ``None`` if
    the architecture uses unsupported post-head transforms (such as logit
    soft-capping, logit scaling, or sharded vocab heads) or an unrecognized
    layout so callers cleanly fall back to full ``model(inputs)``.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        return None

    backbone: Any = None
    nested = getattr(inner, "language_model", None)
    if nested is not None and callable(nested):
        backbone = nested
    elif callable(inner):
        backbone = inner
    else:
        return None

    # Require a hidden-state backbone (must have layers + embedding, never lm_head).
    if hasattr(backbone, "lm_head") or not hasattr(backbone, "layers"):
        return None
    embed = getattr(backbone, "embed_tokens", None) or getattr(
        backbone, "embedding", None
    )
    if embed is None:
        return None
    if _has_custom_logit_postproc(model, backbone):
        return None

    args = getattr(model, "args", None)
    text_args = getattr(args, "text", None) if args is not None else None
    tied = getattr(text_args, "tie_word_embeddings", None)
    if tied is None and args is not None:
        tied = getattr(args, "tie_word_embeddings", None)

    head_fn: Optional[Callable[[mx.array], mx.array]] = None
    if tied is True:
        as_linear = getattr(embed, "as_linear", None)
        if callable(as_linear):
            head_fn = as_linear
    else:
        lm_head = getattr(model, "lm_head", None)
        if callable(lm_head):
            head_fn = lm_head
        elif tied is not False:
            as_linear = getattr(embed, "as_linear", None)
            if callable(as_linear):
                head_fn = as_linear

    if head_fn is None:
        return None
    return backbone, head_fn


def response_span_from_sequences(
    sequences: Sequence[TokenizedSequence],
) -> tuple[int, int]:
    """Compute tight shifted ``(start, end)`` response span for a collated batch."""
    if not sequences:
        return (0, 0)
    max_len = max(max(seq.total_len for seq in sequences), 2)
    target_len = max_len - 1
    starts = [max(0, seq.prompt_len - 1) for seq in sequences]
    ends = [
        max(s, min(seq.total_len - 1, target_len)) for seq, s in zip(sequences, starts)
    ]
    start = min(starts)
    end = max(ends)
    return (start, max(start, end))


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
            succeeds, only ``hidden[:, start:end, :]`` is projected through the
            vocabulary head, avoiding full-sequence ``[B, T - 1, V]`` logits.
            Falls back cleanly to full logits for unsupported models.

    Returns:
        ``(masked_token_logps, sum_logps, token_counts)``:
          - ``masked_token_logps``: ``[B, T - 1]`` float32
          - ``sum_logps``: ``[B]`` float32
          - ``token_counts``: ``[B]`` float32
    """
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
            span_logps = per_token_logprobs_from_logits(
                logits_span, targets[:, start:end]
            )
            span_mask = mask[:, start:end]
            masked_span = span_logps * span_mask
            sum_logps = mx.sum(masked_span, axis=-1)
            token_counts = mx.sum(span_mask, axis=-1)
            if start > 0 or end < seq_len:
                masked_logps = mx.pad(masked_span, [(0, 0), (start, seq_len - end)])
            else:
                masked_logps = masked_span
            return masked_logps, sum_logps, token_counts

        # Unsupported architecture fallback: full logits restricted to span.
        if start > 0 or end < seq_len:
            span_indicator = mx.pad(
                mx.ones((1, end - start), dtype=mx.float32),
                [(0, 0), (start, seq_len - end)],
            )
            mask = mask * span_indicator

    logits = model(inputs)
    token_logps = per_token_logprobs_from_logits(logits, targets)
    masked_logps = token_logps * mask
    sum_logps = mx.sum(masked_logps, axis=-1)
    token_counts = mx.sum(mask, axis=-1)
    return masked_logps, sum_logps, token_counts


def mean_logprobs(sum_logps: mx.array, token_counts: mx.array) -> mx.array:
    """Length-normalized sequence log-probabilities guarded against empty completions."""
    return sum_logps / mx.maximum(token_counts, 1.0)


def _auto_model_fingerprint(model: nn.Module, *, disable_lora: bool) -> str:
    """Build a lightweight deterministic fingerprint for reference logprob caching."""
    h = hashlib.sha256()
    h.update(type(model).__qualname__.encode("utf-8"))
    h.update(f"|disable_lora={int(disable_lora)}".encode("utf-8"))
    flat_params = sorted(tree_flatten(model.parameters()), key=lambda kv: kv[0])
    for name, arr in flat_params:
        h.update(f"|{name}:{tuple(arr.shape)}:{arr.dtype}".encode("utf-8"))
        if not disable_lora and _is_adapter_param_name(name, _ADAPTER_LEAF_NAMES):
            mx.eval(arr)
            np_arr = np.array(
                arr.astype(mx.float32) if arr.dtype == mx.bfloat16 else arr,
                copy=False,
            )
            h.update(np_arr.tobytes())
    return h.hexdigest()


def compute_ref_cache_hash(
    pairs: Sequence[PreferencePair],
    *,
    length_normalize: bool = False,
    disable_lora: bool = True,
    pad_token_id: int = 0,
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


def save_ref_logprobs_cache(
    cache_path: str | Path,
    ref_logps: Sequence[tuple[float, float]],
    *,
    cache_hash: str,
    length_normalize: bool = False,
    disable_lora: bool = True,
) -> Path:
    """Atomically persist hash-tagged reference log-probabilities to JSON."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _REF_CACHE_VERSION,
        "cache_hash": cache_hash,
        "num_pairs": len(ref_logps),
        "length_normalize": bool(length_normalize),
        "disable_lora": bool(disable_lora),
        "ref_logprobs": [[float(rc), float(rr)] for rc, rr in ref_logps],
    }
    tmp_path = path.with_name(f".{path.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)
    return path


def load_ref_logprobs_cache(
    cache_path: str | Path,
    *,
    expected_hash: str,
    expected_count: int,
    strict: bool = True,
) -> Optional[list[tuple[float, float]]]:
    """Load and hash-verify cached reference log-probabilities.

    When ``strict=True``, raises ``ValueError`` on version, hash, count, or
    finiteness mismatches so stale caches are never silently reused. When
    ``strict=False``, returns ``None`` on mismatch.
    """
    path = Path(cache_path)
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    def _mismatch(msg: str) -> Optional[list[tuple[float, float]]]:
        if strict:
            raise ValueError(f"Invalid ref logprob cache '{path}': {msg}")
        return None

    if not isinstance(payload, dict) or payload.get("version") != _REF_CACHE_VERSION:
        return _mismatch(f"unsupported version {payload.get('version')!r}")
    if payload.get("cache_hash") != expected_hash:
        return _mismatch(
            f"hash mismatch (expected {expected_hash[:12]}, "
            f"got {str(payload.get('cache_hash'))[:12]})"
        )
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
        rc, rr = float(item[0]), float(item[1])
        if not (math.isfinite(rc) and math.isfinite(rr)):
            return _mismatch(f"non-finite value at index {idx}")
        out.append((rc, rr))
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

    When ``cache_path`` is provided, checks for a hash-verified cache on disk
    before running forward passes and atomically writes newly computed values.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    cache_hash: Optional[str] = None
    if cache_path is not None:
        fp = (
            model_fingerprint
            if model_fingerprint is not None
            else _auto_model_fingerprint(model, disable_lora=disable_lora)
        )
        cache_hash = compute_ref_cache_hash(
            pairs,
            length_normalize=length_normalize,
            disable_lora=disable_lora,
            pad_token_id=pad_token_id,
            model_fingerprint=fp,
        )
        cached = load_ref_logprobs_cache(
            cache_path,
            expected_hash=cache_hash,
            expected_count=len(pairs),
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

            for cl, rl in zip(c_list, r_list):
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
    return [
        PreferencePair(
            chosen=p.chosen,
            rejected=p.rejected,
            ref_chosen_logp=float(rc),
            ref_rejected_logp=float(rr),
        )
        for p, (rc, rr) in zip(pair_list, ref_logps)
    ]
