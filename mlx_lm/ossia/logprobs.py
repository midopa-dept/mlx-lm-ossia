# Copyright © 2026 midopa-dept

"""Exact float32 per-token log-probabilities via fused Metal cross-entropy.

Uses ``-mx.fast.cross_entropy(logits, targets)`` directly so MLX never
materializes a full ``[B, L, V]`` float32 ``log_softmax`` tensor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import mlx.core as mx
import mlx.nn as nn

from ..tuner.utils import disable_adapters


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


def sequence_logprobs(
    model: nn.Module,
    tokens: mx.array,
    response_mask: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute response-masked float32 per-token, summed, and counted log-probs.

    Args:
        model: Causal LM returning logits of shape ``[B, L, V]``.
        tokens: ``[B, T]`` integer token IDs (``T >= 2``).
        response_mask: ``[B, T - 1]`` binary mask (1.0 on completion tokens, 0.0 else).

    Returns:
        ``(masked_token_logps, sum_logps, token_counts)``:
          - ``masked_token_logps``: ``[B, T - 1]`` float32
          - ``sum_logps``: ``[B]`` float32
          - ``token_counts``: ``[B]`` float32
    """
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:].astype(mx.int32)
    logits = model(inputs)
    token_logps = per_token_logprobs_from_logits(logits, targets)
    mask = response_mask.astype(mx.float32)
    masked_logps = token_logps * mask
    sum_logps = mx.sum(masked_logps, axis=-1)
    token_counts = mx.sum(mask, axis=-1)
    return masked_logps, sum_logps, token_counts


def mean_logprobs(sum_logps: mx.array, token_counts: mx.array) -> mx.array:
    """Length-normalized sequence log-probabilities guarded against empty completions."""
    return sum_logps / mx.maximum(token_counts, 1.0)


def precompute_ref_logprobs(
    model: nn.Module,
    pairs: Sequence[PreferencePair],
    *,
    batch_size: int = 1,
    pad_token_id: int = 0,
    disable_lora: bool = True,
    length_normalize: bool = False,
) -> list[tuple[float, float]]:
    """Precompute scalar ``(ref_chosen_logp, ref_rejected_logp)`` for offline DPO.

    Runs once before training in eval/no-grad mode, eliminating reference-model
    memory overhead during training and halving per-step forward compute. Set
    ``disable_lora=False`` when an already-loaded SFT adapter serves as ``pi_ref``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    was_training = model.training
    model.eval()
    results: list[tuple[float, float]] = []

    def _run() -> None:
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            chosen_toks, chosen_mask = collate_sequences(
                [p.chosen for p in chunk], pad_token_id=pad_token_id
            )
            _, c_sum, c_cnt = sequence_logprobs(model, chosen_toks, chosen_mask)
            c_val = mean_logprobs(c_sum, c_cnt) if length_normalize else c_sum
            mx.eval(c_val)
            c_list = [float(x) for x in c_val.tolist()]

            rej_toks, rej_mask = collate_sequences(
                [p.rejected for p in chunk], pad_token_id=pad_token_id
            )
            _, r_sum, r_cnt = sequence_logprobs(model, rej_toks, rej_mask)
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
