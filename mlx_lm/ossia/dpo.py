# Copyright © 2026 midopa-dept

"""DPO (offline precomputed ref + RPO + exact chain-rule split) and SimPO trainers.

Key features for 16GB Apple Silicon unified memory:
- Offline DPO precomputes scalar ``(ref_chosen_logp, ref_rejected_logp)`` once
  before training (with optional hash-verified disk caching) so no second
  reference model resides in memory during training.
- Optional DPO+NLL (RPO) regularization (``rpo_alpha > 0``) adds per-token
  chosen NLL alongside ``chosen_delta`` / ``rejected_delta`` telemetry to
  detect and mitigate likelihood displacement.
- Exact chain-rule split mode (``split_backward=True``) computes detached
  margins in the active model mode and runs separate chosen and rejected
  backward passes (replaying MLX global RNG per branch), holding one branch's
  logits tensor at a time while matching joint backward gradients under
  deterministic forwards or MLX-PRNG-only stochasticity.
- Uses verified response-span vocab projection, ``AdamW(..., bias_correction=True)``,
  ``clip_grad_norm``, pair-weighted gradient accumulation, immutable-generation
  resumable checkpoints, and ``max_hours`` graceful deadline exit.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from .checkpoint import (
    CheckpointState,
    capture_mlx_rng_state,
    load_checkpoint,
    peek_checkpoint,
    restore_mlx_rng_state,
    save_checkpoint,
)
from .logprobs import (
    PreferencePair,
    attach_ref_logprobs,
    collate_sequences,
    compute_base_model_digest,
    mean_logprobs,
    precompute_ref_logprobs,
    response_span_from_sequences,
    sequence_logprobs,
)
from .utils import LoRAConfig, find_active_dropout_modules, has_grad_checkpoint


@dataclass(slots=True)
class DPOConfig:
    """Hyperparameters for offline DPO / RPO training."""

    beta: float = 0.1
    label_smoothing: float = 0.0
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 1
    grad_accum_steps: int = 1
    epochs: int = 1
    max_steps: Optional[int] = None
    split_backward: bool = True
    length_normalize: bool = False
    pad_token_id: int = 0
    seed: int = 42
    rpo_alpha: float = 0.0
    ref_cache_path: Optional[str | Path] = None
    checkpoint_dir: Optional[str | Path] = None
    save_every_steps: int = 0
    resume_from: Optional[str | Path] = None
    max_hours: Optional[float] = None


@dataclass(slots=True)
class SimPOConfig:
    """Hyperparameters for reference-free SimPO training."""

    beta: float = 2.0
    gamma: float = 1.0
    label_smoothing: float = 0.0
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 1
    grad_accum_steps: int = 1
    epochs: int = 1
    max_steps: Optional[int] = None
    split_backward: bool = True
    pad_token_id: int = 0
    seed: int = 42
    checkpoint_dir: Optional[str | Path] = None
    save_every_steps: int = 0
    resume_from: Optional[str | Path] = None
    max_hours: Optional[float] = None


@dataclass(slots=True)
class StepMetrics:
    """Per-optimizer-step telemetry."""

    step: int
    loss: float
    chosen_reward: float
    rejected_reward: float
    margin: float
    accuracy: float
    grad_norm: float
    step_time_s: float
    tokens: int
    tokens_per_s: float
    peak_memory_gb: float
    chosen_delta: Optional[float] = None
    rejected_delta: Optional[float] = None
    nll_loss: Optional[float] = None


@dataclass(slots=True)
class PreferenceTrainResult:
    """Summary returned by ``train_dpo`` and ``train_simpo``."""

    algorithm: str
    steps: list[StepMetrics] = field(default_factory=list)
    ref_precompute_time_s: float = 0.0
    total_time_s: float = 0.0
    peak_memory_gb: float = 0.0
    total_tokens: int = 0
    stopped_at_deadline: bool = False
    resumed_from_step: int = 0
    exit_reason: str = "completed"
    saved_generation: Optional[str] = None
    resumed_generation: Optional[str] = None

    @property
    def initial_loss(self) -> float:
        return self.steps[0].loss if self.steps else 0.0

    @property
    def final_loss(self) -> float:
        return self.steps[-1].loss if self.steps else 0.0

    @property
    def initial_margin(self) -> float:
        return self.steps[0].margin if self.steps else 0.0

    @property
    def final_margin(self) -> float:
        return self.steps[-1].margin if self.steps else 0.0


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if min_val is not None:
        if strict_min and fval <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {value!r}")
        if not strict_min and fval < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {value!r}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {value!r}")
    return fval


def _validate_int(value: Any, name: str, *, min_val: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {value!r}")
    return value


def _validate_loss_hyperparams(
    *,
    beta: float,
    label_smoothing: float,
    rpo_alpha: float = 0.0,
    gamma: Optional[float] = None,
) -> None:
    _validate_finite_float(beta, "beta", min_val=0.0)
    _validate_finite_float(label_smoothing, "label_smoothing", min_val=0.0, max_val=1.0)
    _validate_finite_float(rpo_alpha, "rpo_alpha", min_val=0.0)
    if gamma is not None:
        _validate_finite_float(gamma, "gamma")


def _validate_loop_config(
    *,
    algorithm: str,
    pairs: Sequence[PreferencePair],
    batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    max_steps: Optional[int],
    learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    pad_token_id: int,
    seed: int,
    checkpoint_dir: Optional[str | Path],
    save_every_steps: int,
    max_hours: Optional[float],
) -> None:
    if not pairs:
        raise ValueError(f"{algorithm} requires at least one PreferencePair.")
    _validate_int(batch_size, "batch_size", min_val=1)
    _validate_int(grad_accum_steps, "grad_accum_steps", min_val=1)
    _validate_int(epochs, "epochs", min_val=1)
    if max_steps is not None:
        _validate_int(max_steps, "max_steps", min_val=1)
    _validate_finite_float(learning_rate, "learning_rate", min_val=0.0)
    _validate_finite_float(weight_decay, "weight_decay", min_val=0.0)
    _validate_finite_float(max_grad_norm, "max_grad_norm", min_val=0.0, strict_min=True)
    _validate_int(pad_token_id, "pad_token_id", min_val=0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    _validate_int(save_every_steps, "save_every_steps", min_val=0)
    if max_hours is not None:
        _validate_finite_float(max_hours, "max_hours", min_val=0.0)
    if (max_hours is not None or save_every_steps > 0) and checkpoint_dir is None:
        raise ValueError(
            "checkpoint_dir is required when max_hours is set or save_every_steps > 0 "
            "so resumable training state is never silently dropped."
        )


def _compute_dataset_digest(pairs: Sequence[PreferencePair]) -> str:
    h = hashlib.sha256()
    h.update(f"pairs_v2|{len(pairs)}".encode("utf-8"))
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


def _compute_ref_digest(pairs: Sequence[PreferencePair]) -> Optional[str]:
    if any(p.ref_chosen_logp is None or p.ref_rejected_logp is None for p in pairs):
        return None
    entries = [[float(p.ref_chosen_logp), float(p.ref_rejected_logp)] for p in pairs]
    canonical = json.dumps(entries, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _assert_no_stochastic_grad_checkpoint(
    model: nn.Module, *, require_training_mode: bool = False
) -> None:
    if require_training_mode and not model.training:
        return
    if not has_grad_checkpoint(model):
        return
    dropouts = find_active_dropout_modules(model, exclude_lora=False)
    if dropouts:
        mod_name, prob = dropouts[0]
        raise ValueError(
            f"Gradient checkpointing cannot be combined with nonzero dropout "
            f"({prob:.3g} on '{mod_name}'): mx.checkpoint recomputes forwards "
            "without capturing RNG state, breaking deterministic backward and "
            "RNG replay in both split and joint modes. Set dropout=0.0 or "
            "disable grad_checkpoint."
        )


def _check_split_dropout(model: nn.Module) -> None:
    dropouts = find_active_dropout_modules(model, exclude_lora=False)
    if dropouts:
        name, p = dropouts[0]
        warnings.warn(
            f"Module '{name}' has dropout={p:.3g} > 0 with split_backward=True; "
            "split mode replays MLX global RNG per branch, while custom non-MLX "
            "stochastic modules require split_backward=False.",
            RuntimeWarning,
            stacklevel=3,
        )


def _seq_scores(
    model: nn.Module,
    tokens: mx.array,
    response_mask: mx.array,
    *,
    length_normalize: bool,
    response_span: Optional[tuple[int, int]] = None,
) -> tuple[mx.array, mx.array]:
    """Return ``(score_for_margin, mean_token_logps)``."""
    _, sum_logps, counts = sequence_logprobs(
        model, tokens, response_mask, response_span=response_span
    )
    mean_lp = mean_logprobs(sum_logps, counts)
    score = mean_lp if length_normalize else sum_logps
    return score, mean_lp


def _dpo_deltas_and_logits(
    policy_chosen_logps: mx.array,
    policy_rejected_logps: mx.array,
    ref_chosen_logps: mx.array,
    ref_rejected_logps: mx.array,
    beta: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    chosen_delta = policy_chosen_logps - ref_chosen_logps
    rejected_delta = policy_rejected_logps - ref_rejected_logps
    chosen_rewards = beta * chosen_delta
    rejected_rewards = beta * rejected_delta
    logits = chosen_rewards - rejected_rewards
    return chosen_delta, rejected_delta, chosen_rewards, rejected_rewards, logits


def _simpo_rewards_and_logits(
    policy_chosen_mean_logps: mx.array,
    policy_rejected_mean_logps: mx.array,
    beta: float,
    gamma: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    chosen_rewards = beta * policy_chosen_mean_logps
    rejected_rewards = beta * policy_rejected_mean_logps
    raw_margin = chosen_rewards - rejected_rewards
    logits = raw_margin - gamma
    return chosen_rewards, rejected_rewards, raw_margin, logits


def dpo_loss_and_metrics(
    policy_chosen_logps: mx.array,
    policy_rejected_logps: mx.array,
    ref_chosen_logps: mx.array,
    ref_rejected_logps: mx.array,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    rpo_alpha: float = 0.0,
    policy_chosen_mean_logps: Optional[mx.array] = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute scalar DPO / RPO loss and likelihood-displacement telemetry.

    When ``rpo_alpha > 0.0``, adds ``rpo_alpha * mean(-policy_chosen_mean_logps)``
    where each pair contributes its per-token mean chosen NLL with equal weight
    across pairs. Requires ``policy_chosen_mean_logps`` whenever ``rpo_alpha > 0.0``.
    """
    _validate_loss_hyperparams(
        beta=beta, label_smoothing=label_smoothing, rpo_alpha=rpo_alpha
    )
    if rpo_alpha > 0.0 and policy_chosen_mean_logps is None:
        raise ValueError("policy_chosen_mean_logps is required when rpo_alpha > 0.0.")

    chosen_delta, rejected_delta, chosen_rewards, rejected_rewards, logits = (
        _dpo_deltas_and_logits(
            policy_chosen_logps,
            policy_rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
            beta,
        )
    )

    if label_smoothing > 0.0:
        losses = (1.0 - label_smoothing) * nn.softplus(
            -logits
        ) + label_smoothing * nn.softplus(logits)
    else:
        losses = nn.softplus(-logits)

    dpo_loss = mx.mean(losses)
    metrics: dict[str, mx.array] = {
        "chosen_reward": mx.mean(chosen_rewards),
        "rejected_reward": mx.mean(rejected_rewards),
        "chosen_delta": mx.mean(chosen_delta),
        "rejected_delta": mx.mean(rejected_delta),
        "margin": mx.mean(logits),
        "accuracy": mx.mean((logits > 0.0).astype(mx.float32)),
    }
    if policy_chosen_mean_logps is not None:
        nll_loss = mx.mean(-policy_chosen_mean_logps)
        metrics["nll_loss"] = nll_loss
        loss = dpo_loss + rpo_alpha * nll_loss if rpo_alpha > 0.0 else dpo_loss
    else:
        loss = dpo_loss

    return loss, metrics


def simpo_loss_and_metrics(
    policy_chosen_mean_logps: mx.array,
    policy_rejected_mean_logps: mx.array,
    *,
    beta: float = 2.0,
    gamma: float = 1.0,
    label_smoothing: float = 0.0,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute reference-free SimPO loss and diagnostic reward metrics.

    ``chosen_delta`` and ``rejected_delta`` are omitted because SimPO has no
    reference policy (reported as ``None`` / N/A on ``StepMetrics``).
    """
    _validate_loss_hyperparams(beta=beta, label_smoothing=label_smoothing, gamma=gamma)
    chosen_rewards, rejected_rewards, raw_margin, logits = _simpo_rewards_and_logits(
        policy_chosen_mean_logps, policy_rejected_mean_logps, beta, gamma
    )

    if label_smoothing > 0.0:
        losses = (1.0 - label_smoothing) * nn.softplus(
            -logits
        ) + label_smoothing * nn.softplus(logits)
    else:
        losses = nn.softplus(-logits)

    loss = mx.mean(losses)
    metrics = {
        "chosen_reward": mx.mean(chosen_rewards),
        "rejected_reward": mx.mean(rejected_rewards),
        "margin": mx.mean(raw_margin),
        "accuracy": mx.mean((raw_margin > 0.0).astype(mx.float32)),
        "nll_loss": mx.mean(-policy_chosen_mean_logps),
    }
    return loss, metrics


def dpo_step_grads_joint(
    model: nn.Module,
    chosen_tokens: mx.array,
    chosen_mask: mx.array,
    rejected_tokens: mx.array,
    rejected_mask: mx.array,
    ref_chosen_logps: mx.array,
    ref_rejected_logps: mx.array,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    length_normalize: bool = False,
    rpo_alpha: float = 0.0,
    chosen_span: Optional[tuple[int, int]] = None,
    rejected_span: Optional[tuple[int, int]] = None,
) -> tuple[mx.array, dict[str, mx.array], Any]:
    """Compute DPO / RPO loss, metrics, and gradients via a standard joint pass."""
    _validate_loss_hyperparams(
        beta=beta, label_smoothing=label_smoothing, rpo_alpha=rpo_alpha
    )
    _assert_no_stochastic_grad_checkpoint(model, require_training_mode=True)
    metrics_box: dict[str, mx.array] = {}

    def loss_fn(m: nn.Module) -> mx.array:
        pi_w, pi_w_mean = _seq_scores(
            m,
            chosen_tokens,
            chosen_mask,
            length_normalize=length_normalize,
            response_span=chosen_span,
        )
        pi_l, _ = _seq_scores(
            m,
            rejected_tokens,
            rejected_mask,
            length_normalize=length_normalize,
            response_span=rejected_span,
        )
        loss, metrics = dpo_loss_and_metrics(
            pi_w,
            pi_l,
            ref_chosen_logps,
            ref_rejected_logps,
            beta=beta,
            label_smoothing=label_smoothing,
            rpo_alpha=rpo_alpha,
            policy_chosen_mean_logps=pi_w_mean,
        )
        metrics_box.update(metrics)
        return loss

    loss, grads = nn.value_and_grad(model, loss_fn)(model)
    return loss, metrics_box, grads


def dpo_step_grads_split(
    model: nn.Module,
    chosen_tokens: mx.array,
    chosen_mask: mx.array,
    rejected_tokens: mx.array,
    rejected_mask: mx.array,
    ref_chosen_logps: mx.array,
    ref_rejected_logps: mx.array,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    length_normalize: bool = False,
    rpo_alpha: float = 0.0,
    chosen_span: Optional[tuple[int, int]] = None,
    rejected_span: Optional[tuple[int, int]] = None,
) -> tuple[mx.array, dict[str, mx.array], Any]:
    """Exact chain-rule split DPO / RPO gradient computation.

    Keeps the model in its active mode (never toggling ``eval()``) across
    detached scoring and both gradient passes, and replays MLX global RNG
    per branch so chosen and rejected passes match ``dpo_step_grads_joint``
    while keeping only one branch's logits tensor resident at a time.

    Mathematical identity:
        Let z_i = beta * (logp_w_i - ref_w_i) - beta * (logp_l_i - ref_l_i).
        L = (1/B) * sum_i [(1 - eps)*softplus(-z_i) + eps*softplus(z_i)]
            + (rpo_alpha/B) * sum_i (-mean_logp_w_i)
        w_i = stop_gradient((1/B) * beta * (sigmoid(-z_i) - eps))
        grad_theta L = grad_theta(-sum_i w_i * logp_w_i - (rpo_alpha/B) * sum_i mean_logp_w_i)
                       + grad_theta(+sum_i w_i * logp_l_i)
    """
    _validate_loss_hyperparams(
        beta=beta, label_smoothing=label_smoothing, rpo_alpha=rpo_alpha
    )
    _assert_no_stochastic_grad_checkpoint(model, require_training_mode=True)
    rng_w = capture_mlx_rng_state()
    pi_w_val, pi_w_mean_val = _seq_scores(
        model,
        chosen_tokens,
        chosen_mask,
        length_normalize=length_normalize,
        response_span=chosen_span,
    )
    mx.eval(pi_w_val, pi_w_mean_val)

    rng_l = capture_mlx_rng_state()
    pi_l_val, _ = _seq_scores(
        model,
        rejected_tokens,
        rejected_mask,
        length_normalize=length_normalize,
        response_span=rejected_span,
    )
    mx.eval(pi_l_val)
    rng_end = capture_mlx_rng_state()

    loss, metrics = dpo_loss_and_metrics(
        pi_w_val,
        pi_l_val,
        ref_chosen_logps,
        ref_rejected_logps,
        beta=beta,
        label_smoothing=label_smoothing,
        rpo_alpha=rpo_alpha,
        policy_chosen_mean_logps=pi_w_mean_val,
    )
    _, _, _, _, logits = _dpo_deltas_and_logits(
        pi_w_val, pi_l_val, ref_chosen_logps, ref_rejected_logps, beta
    )
    batch_size = float(logits.shape[0])
    weights = mx.stop_gradient(
        (beta / batch_size) * (mx.sigmoid(-logits) - label_smoothing)
    )
    mx.eval(loss, metrics, weights)

    def chosen_obj(m: nn.Module) -> mx.array:
        pi_w, pi_w_mean = _seq_scores(
            m,
            chosen_tokens,
            chosen_mask,
            length_normalize=length_normalize,
            response_span=chosen_span,
        )
        obj = -mx.sum(weights * pi_w)
        if rpo_alpha > 0.0:
            obj = obj - (rpo_alpha / batch_size) * mx.sum(pi_w_mean)
        return obj

    restore_mlx_rng_state(rng_w)
    _, grads_w = nn.value_and_grad(model, chosen_obj)(model)
    mx.eval(grads_w)

    def rejected_obj(m: nn.Module) -> mx.array:
        pi_l, _ = _seq_scores(
            m,
            rejected_tokens,
            rejected_mask,
            length_normalize=length_normalize,
            response_span=rejected_span,
        )
        return mx.sum(weights * pi_l)

    restore_mlx_rng_state(rng_l)
    _, grads_l = nn.value_and_grad(model, rejected_obj)(model)
    grads = tree_map(lambda gw, gl: gw + gl, grads_w, grads_l)
    mx.eval(grads)
    restore_mlx_rng_state(rng_end)

    return loss, metrics, grads


def simpo_step_grads_joint(
    model: nn.Module,
    chosen_tokens: mx.array,
    chosen_mask: mx.array,
    rejected_tokens: mx.array,
    rejected_mask: mx.array,
    *,
    beta: float = 2.0,
    gamma: float = 1.0,
    label_smoothing: float = 0.0,
    chosen_span: Optional[tuple[int, int]] = None,
    rejected_span: Optional[tuple[int, int]] = None,
) -> tuple[mx.array, dict[str, mx.array], Any]:
    """Compute SimPO loss, metrics, and gradients via a standard joint pass."""
    _validate_loss_hyperparams(beta=beta, label_smoothing=label_smoothing, gamma=gamma)
    _assert_no_stochastic_grad_checkpoint(model, require_training_mode=True)
    metrics_box: dict[str, mx.array] = {}

    def loss_fn(m: nn.Module) -> mx.array:
        pi_w, _ = _seq_scores(
            m,
            chosen_tokens,
            chosen_mask,
            length_normalize=True,
            response_span=chosen_span,
        )
        pi_l, _ = _seq_scores(
            m,
            rejected_tokens,
            rejected_mask,
            length_normalize=True,
            response_span=rejected_span,
        )
        loss, metrics = simpo_loss_and_metrics(
            pi_w,
            pi_l,
            beta=beta,
            gamma=gamma,
            label_smoothing=label_smoothing,
        )
        metrics_box.update(metrics)
        return loss

    loss, grads = nn.value_and_grad(model, loss_fn)(model)
    return loss, metrics_box, grads


def simpo_step_grads_split(
    model: nn.Module,
    chosen_tokens: mx.array,
    chosen_mask: mx.array,
    rejected_tokens: mx.array,
    rejected_mask: mx.array,
    *,
    beta: float = 2.0,
    gamma: float = 1.0,
    label_smoothing: float = 0.0,
    chosen_span: Optional[tuple[int, int]] = None,
    rejected_span: Optional[tuple[int, int]] = None,
) -> tuple[mx.array, dict[str, mx.array], Any]:
    """Exact chain-rule split SimPO gradient computation.

    Preserves the model's active mode across detached scoring and both backward
    passes and replays MLX global RNG per branch.
    """
    _validate_loss_hyperparams(beta=beta, label_smoothing=label_smoothing, gamma=gamma)
    _assert_no_stochastic_grad_checkpoint(model, require_training_mode=True)
    rng_w = capture_mlx_rng_state()
    pi_w_val, _ = _seq_scores(
        model,
        chosen_tokens,
        chosen_mask,
        length_normalize=True,
        response_span=chosen_span,
    )
    mx.eval(pi_w_val)

    rng_l = capture_mlx_rng_state()
    pi_l_val, _ = _seq_scores(
        model,
        rejected_tokens,
        rejected_mask,
        length_normalize=True,
        response_span=rejected_span,
    )
    mx.eval(pi_l_val)
    rng_end = capture_mlx_rng_state()

    loss, metrics = simpo_loss_and_metrics(
        pi_w_val,
        pi_l_val,
        beta=beta,
        gamma=gamma,
        label_smoothing=label_smoothing,
    )
    _, _, _, logits = _simpo_rewards_and_logits(pi_w_val, pi_l_val, beta, gamma)
    batch_size = float(logits.shape[0])
    weights = mx.stop_gradient(
        (beta / batch_size) * (mx.sigmoid(-logits) - label_smoothing)
    )
    mx.eval(loss, metrics, weights)

    def chosen_obj(m: nn.Module) -> mx.array:
        pi_w, _ = _seq_scores(
            m,
            chosen_tokens,
            chosen_mask,
            length_normalize=True,
            response_span=chosen_span,
        )
        return -mx.sum(weights * pi_w)

    restore_mlx_rng_state(rng_w)
    _, grads_w = nn.value_and_grad(model, chosen_obj)(model)
    mx.eval(grads_w)

    def rejected_obj(m: nn.Module) -> mx.array:
        pi_l, _ = _seq_scores(
            m,
            rejected_tokens,
            rejected_mask,
            length_normalize=True,
            response_span=rejected_span,
        )
        return mx.sum(weights * pi_l)

    restore_mlx_rng_state(rng_l)
    _, grads_l = nn.value_and_grad(model, rejected_obj)(model)
    grads = tree_map(lambda gw, gl: gw + gl, grads_w, grads_l)
    mx.eval(grads)
    restore_mlx_rng_state(rng_end)

    return loss, metrics, grads


def _run_preference_loop(
    *,
    algorithm: str,
    model: nn.Module,
    pairs: Sequence[PreferencePair],
    batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    max_steps: Optional[int],
    learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    pad_token_id: int,
    seed: int,
    split_backward: bool,
    step_grad_fn: Callable[
        [Sequence[PreferencePair]],
        tuple[mx.array, dict[str, mx.array], Any, int],
    ],
    base_model_digest: str,
    dataset_digest: str,
    ref_digest: Optional[str],
    train_config: dict[str, Any],
    ref_precompute_time_s: float = 0.0,
    on_step: Optional[Callable[[StepMetrics], None]] = None,
    checkpoint_dir: Optional[str | Path] = None,
    save_every_steps: int = 0,
    resume_from: Optional[str | Path] = None,
    max_hours: Optional[float] = None,
    lora_config: Optional[LoRAConfig] = None,
) -> PreferenceTrainResult:
    _validate_loop_config(
        algorithm=algorithm,
        pairs=pairs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        epochs=epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        pad_token_id=pad_token_id,
        seed=seed,
        checkpoint_dir=checkpoint_dir,
        save_every_steps=save_every_steps,
        max_hours=max_hours,
    )
    if split_backward:
        _check_split_dropout(model)

    optimizer = optim.AdamW(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        bias_correction=True,
    )

    opt_step = 0
    total_tokens = 0
    start_epoch = 0
    start_sample_index = 0
    resumed_from_step = 0
    resumed_generation: Optional[str] = None
    saved_generation: Optional[str] = None

    if resume_from is not None:
        ckpt_state = load_checkpoint(
            resume_from,
            model,
            optimizer,
            expected_algorithm=algorithm,
            expected_base_model_digest=base_model_digest,
            expected_dataset_digest=dataset_digest,
            expected_ref_digest=ref_digest,
            expected_train_config=train_config,
            expected_lora_config=lora_config,
            expected_num_pairs=len(pairs),
            restore_rng=True,
        )
        opt_step = ckpt_state.step
        resumed_from_step = ckpt_state.step
        start_epoch = ckpt_state.epoch
        start_sample_index = ckpt_state.sample_index
        total_tokens = ckpt_state.total_tokens
        resumed_generation = ckpt_state.generation
    else:
        mx.random.seed(seed)

    rng = random.Random(seed)
    indices = list(range(len(pairs)))

    mx.reset_peak_memory()
    model.train()
    train_t0 = time.perf_counter()
    deadline = train_t0 + max_hours * 3600.0 if max_hours is not None else None

    step_records: list[StepMetrics] = []
    stopped_at_deadline = False

    if start_epoch >= epochs or (max_steps is not None and opt_step >= max_steps):
        return PreferenceTrainResult(
            algorithm=algorithm,
            steps=step_records,
            ref_precompute_time_s=ref_precompute_time_s,
            total_time_s=time.perf_counter() - train_t0,
            peak_memory_gb=mx.get_peak_memory() / (1024.0**3),
            total_tokens=total_tokens,
            stopped_at_deadline=False,
            resumed_from_step=resumed_from_step,
            exit_reason="already_completed",
            saved_generation=None,
            resumed_generation=resumed_generation,
        )

    acc_grads: Any = None
    acc_loss = 0.0
    acc_chosen_r = 0.0
    acc_rejected_r = 0.0
    acc_chosen_d = 0.0
    acc_rejected_d = 0.0
    has_delta = False
    acc_nll = 0.0
    has_nll = False
    acc_margin = 0.0
    acc_acc = 0.0
    acc_tokens = 0
    acc_microbatches = 0
    acc_pairs = 0
    step_t0 = time.perf_counter()

    def _save_progress(next_epoch: int, next_sample: int, done: bool) -> None:
        nonlocal saved_generation
        if checkpoint_dir is None:
            return
        state = CheckpointState(
            algorithm=algorithm,
            step=opt_step,
            epoch=next_epoch,
            sample_index=next_sample,
            total_tokens=total_tokens,
            done=done,
            seed=seed,
        )
        save_checkpoint(
            checkpoint_dir,
            model,
            optimizer,
            state,
            lora_config=lora_config,
            base_model_digest=base_model_digest,
            dataset_digest=dataset_digest,
            ref_digest=ref_digest,
            train_config=train_config,
        )
        saved_generation = state.generation

    def _flush_step() -> None:
        nonlocal opt_step, acc_grads, acc_loss, acc_chosen_r, acc_rejected_r
        nonlocal acc_chosen_d, acc_rejected_d, has_delta, acc_nll, has_nll
        nonlocal acc_margin, acc_acc, acc_tokens, acc_microbatches, acc_pairs
        nonlocal step_t0, total_tokens
        if acc_pairs == 0 or acc_grads is None:
            return
        scale = 1.0 / float(acc_pairs)
        avg_grads = tree_map(lambda g: g * scale, acc_grads)
        clipped_grads, grad_norm = optim.clip_grad_norm(avg_grads, max_grad_norm)
        mx.eval(grad_norm)
        grad_norm_val = float(grad_norm.item())
        if not math.isfinite(grad_norm_val):
            raise ValueError(
                f"Non-finite gradient norm ({grad_norm_val!r}) at {algorithm} "
                f"step {opt_step + 1}; aborting before optimizer update."
            )
        optimizer.update(model, clipped_grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        mx.clear_cache()

        opt_step += 1
        step_dt = max(time.perf_counter() - step_t0, 1e-9)
        total_tokens += acc_tokens
        peak_gb = mx.get_peak_memory() / (1024.0**3)

        rec = StepMetrics(
            step=opt_step,
            loss=acc_loss * scale,
            chosen_reward=acc_chosen_r * scale,
            rejected_reward=acc_rejected_r * scale,
            margin=acc_margin * scale,
            accuracy=acc_acc * scale,
            grad_norm=grad_norm_val,
            step_time_s=step_dt,
            tokens=acc_tokens,
            tokens_per_s=acc_tokens / step_dt,
            peak_memory_gb=peak_gb,
            chosen_delta=(acc_chosen_d * scale) if has_delta else None,
            rejected_delta=(acc_rejected_d * scale) if has_delta else None,
            nll_loss=(acc_nll * scale) if has_nll else None,
        )
        step_records.append(rec)
        if on_step is not None:
            on_step(rec)

        acc_grads = None
        acc_loss = 0.0
        acc_chosen_r = 0.0
        acc_rejected_r = 0.0
        acc_chosen_d = 0.0
        acc_rejected_d = 0.0
        has_delta = False
        acc_nll = 0.0
        has_nll = False
        acc_margin = 0.0
        acc_acc = 0.0
        acc_tokens = 0
        acc_microbatches = 0
        acc_pairs = 0
        step_t0 = time.perf_counter()

    stop_training = False
    hit_max_steps = False
    last_next_epoch = start_epoch
    last_next_sample = start_sample_index
    last_saved_step: Optional[int] = None

    def _save_progress_once(next_epoch: int, next_sample: int, done: bool) -> None:
        nonlocal last_saved_step
        _save_progress(next_epoch, next_sample, done=done)
        last_saved_step = opt_step

    for ep in range(epochs):
        rng.shuffle(indices)
        if ep < start_epoch:
            continue
        begin = start_sample_index if ep == start_epoch else 0
        for start in range(begin, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = [pairs[i] for i in batch_idx]
            batch_pairs = len(batch)
            weight = float(batch_pairs)

            loss, metrics, grads, batch_tokens = step_grad_fn(batch)
            mx.eval(loss, metrics, grads)

            weighted_grads = tree_map(lambda g: g * weight, grads)
            if acc_grads is None:
                acc_grads = weighted_grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, weighted_grads)
            mx.eval(acc_grads)

            acc_loss += float(loss.item()) * weight
            acc_chosen_r += float(metrics["chosen_reward"].item()) * weight
            acc_rejected_r += float(metrics["rejected_reward"].item()) * weight
            if "chosen_delta" in metrics and "rejected_delta" in metrics:
                acc_chosen_d += float(metrics["chosen_delta"].item()) * weight
                acc_rejected_d += float(metrics["rejected_delta"].item()) * weight
                has_delta = True
            if "nll_loss" in metrics:
                acc_nll += float(metrics["nll_loss"].item()) * weight
                has_nll = True
            acc_margin += float(metrics["margin"].item()) * weight
            acc_acc += float(metrics["accuracy"].item()) * weight
            acc_tokens += batch_tokens
            acc_microbatches += 1
            acc_pairs += batch_pairs

            next_start = start + batch_size
            if next_start < len(indices):
                last_next_epoch, last_next_sample = ep, next_start
            else:
                last_next_epoch, last_next_sample = ep + 1, 0

            if acc_microbatches >= grad_accum_steps:
                _flush_step()
                has_more = last_next_epoch < epochs and (
                    max_steps is None or opt_step < max_steps
                )
                if max_steps is not None and opt_step >= max_steps:
                    hit_max_steps = True
                    stop_training = True
                    break
                if (
                    deadline is not None
                    and time.perf_counter() >= deadline
                    and has_more
                ):
                    _save_progress_once(last_next_epoch, last_next_sample, done=False)
                    stopped_at_deadline = True
                    stop_training = True
                    break
                if (
                    save_every_steps > 0
                    and checkpoint_dir is not None
                    and opt_step % save_every_steps == 0
                ):
                    _save_progress_once(
                        last_next_epoch, last_next_sample, done=not has_more
                    )

        # Flush any partial accumulation window at every epoch boundary so
        # epoch-budget extensions match continuous multi-epoch runs exactly.
        if not stop_training and acc_pairs > 0:
            _flush_step()
            last_next_epoch, last_next_sample = ep + 1, 0
            has_more = last_next_epoch < epochs and (
                max_steps is None or opt_step < max_steps
            )
            if max_steps is not None and opt_step >= max_steps:
                hit_max_steps = True
                stop_training = True
            elif deadline is not None and time.perf_counter() >= deadline and has_more:
                _save_progress_once(last_next_epoch, last_next_sample, done=False)
                stopped_at_deadline = True
                stop_training = True
            elif (
                save_every_steps > 0
                and checkpoint_dir is not None
                and opt_step % save_every_steps == 0
            ):
                _save_progress_once(
                    last_next_epoch, last_next_sample, done=not has_more
                )

        if stop_training:
            break

    if (
        not stopped_at_deadline
        and checkpoint_dir is not None
        and last_saved_step != opt_step
    ):
        _save_progress_once(
            last_next_epoch,
            last_next_sample,
            done=(last_next_epoch >= epochs),
        )

    if stopped_at_deadline:
        exit_reason = "deadline"
    elif hit_max_steps and last_next_epoch < epochs:
        exit_reason = "max_steps"
    else:
        exit_reason = "completed"

    total_dt = time.perf_counter() - train_t0
    peak_gb = mx.get_peak_memory() / (1024.0**3)
    return PreferenceTrainResult(
        algorithm=algorithm,
        steps=step_records,
        ref_precompute_time_s=ref_precompute_time_s,
        total_time_s=total_dt,
        peak_memory_gb=peak_gb,
        total_tokens=total_tokens,
        stopped_at_deadline=stopped_at_deadline,
        resumed_from_step=resumed_from_step,
        exit_reason=exit_reason,
        saved_generation=saved_generation,
        resumed_generation=resumed_generation,
    )


def train_dpo(
    model: nn.Module,
    pairs: Sequence[PreferencePair],
    config: Optional[DPOConfig] = None,
    *,
    precompute_ref: bool = True,
    disable_lora_for_ref: bool = True,
    on_step: Optional[Callable[[StepMetrics], None]] = None,
    lora_config: Optional[LoRAConfig] = None,
    ref_model_fingerprint: Optional[str] = None,
) -> PreferenceTrainResult:
    """Train LoRA adapters with offline DPO / RPO (zero extra reference-model memory)."""
    cfg = config if config is not None else DPOConfig()

    # Validate hyperparameters and loop settings BEFORE costly ref precomputation.
    _assert_no_stochastic_grad_checkpoint(model, require_training_mode=False)
    _validate_loss_hyperparams(
        beta=cfg.beta,
        label_smoothing=cfg.label_smoothing,
        rpo_alpha=cfg.rpo_alpha,
    )
    _validate_loop_config(
        algorithm="dpo",
        pairs=pairs,
        batch_size=cfg.batch_size,
        grad_accum_steps=cfg.grad_accum_steps,
        epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        pad_token_id=cfg.pad_token_id,
        seed=cfg.seed,
        checkpoint_dir=cfg.checkpoint_dir,
        save_every_steps=cfg.save_every_steps,
        max_hours=cfg.max_hours,
    )

    base_model_digest = compute_base_model_digest(model)
    dataset_digest = _compute_dataset_digest(pairs)
    resolved_train_config: dict[str, Any] = {
        "algorithm": "dpo",
        "beta": float(cfg.beta),
        "label_smoothing": float(cfg.label_smoothing),
        "rpo_alpha": float(cfg.rpo_alpha),
        "learning_rate": float(cfg.learning_rate),
        "weight_decay": float(cfg.weight_decay),
        "max_grad_norm": float(cfg.max_grad_norm),
        "batch_size": int(cfg.batch_size),
        "grad_accum_steps": int(cfg.grad_accum_steps),
        "split_backward": bool(cfg.split_backward),
        "length_normalize": bool(cfg.length_normalize),
        "pad_token_id": int(cfg.pad_token_id),
        "seed": int(cfg.seed),
    }

    already_complete = False
    if cfg.resume_from is not None:
        peeked = peek_checkpoint(cfg.resume_from)
        if peeked.algorithm != "dpo":
            raise ValueError(
                f"Checkpoint algorithm mismatch: expected 'dpo', "
                f"found '{peeked.algorithm}'."
            )
        if peeked.epoch >= cfg.epochs or (
            cfg.max_steps is not None and peeked.step >= cfg.max_steps
        ):
            already_complete = True

    missing_ref = any(
        p.ref_chosen_logp is None or p.ref_rejected_logp is None for p in pairs
    )
    ref_time = 0.0
    working_pairs = list(pairs)
    if missing_ref and not already_complete:
        if not precompute_ref:
            raise ValueError(
                "Some PreferencePair entries lack ref_chosen_logp/ref_rejected_logp "
                "and precompute_ref=False."
            )
        t0 = time.perf_counter()
        ref_logps = precompute_ref_logprobs(
            model,
            working_pairs,
            batch_size=cfg.batch_size,
            pad_token_id=cfg.pad_token_id,
            disable_lora=disable_lora_for_ref,
            length_normalize=cfg.length_normalize,
            cache_path=cfg.ref_cache_path,
            model_fingerprint=ref_model_fingerprint,
        )
        ref_time = time.perf_counter() - t0
        working_pairs = attach_ref_logprobs(working_pairs, ref_logps)

    ref_digest = _compute_ref_digest(working_pairs)

    def _dpo_batch(batch: Sequence[PreferencePair]):
        chosen_seqs = [p.chosen for p in batch]
        rejected_seqs = [p.rejected for p in batch]
        c_toks, c_mask = collate_sequences(chosen_seqs, pad_token_id=cfg.pad_token_id)
        r_toks, r_mask = collate_sequences(rejected_seqs, pad_token_id=cfg.pad_token_id)
        c_span = response_span_from_sequences(chosen_seqs)
        r_span = response_span_from_sequences(rejected_seqs)
        ref_w = mx.array([float(p.ref_chosen_logp) for p in batch], dtype=mx.float32)
        ref_l = mx.array([float(p.ref_rejected_logp) for p in batch], dtype=mx.float32)

        fn = dpo_step_grads_split if cfg.split_backward else dpo_step_grads_joint
        loss, metrics, grads = fn(
            model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            ref_w,
            ref_l,
            beta=cfg.beta,
            label_smoothing=cfg.label_smoothing,
            length_normalize=cfg.length_normalize,
            rpo_alpha=cfg.rpo_alpha,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        batch_tokens = sum(p.chosen.total_len + p.rejected.total_len for p in batch)
        return loss, metrics, grads, batch_tokens

    return _run_preference_loop(
        algorithm="dpo",
        model=model,
        pairs=working_pairs,
        batch_size=cfg.batch_size,
        grad_accum_steps=cfg.grad_accum_steps,
        epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        pad_token_id=cfg.pad_token_id,
        seed=cfg.seed,
        split_backward=cfg.split_backward,
        step_grad_fn=_dpo_batch,
        base_model_digest=base_model_digest,
        dataset_digest=dataset_digest,
        ref_digest=ref_digest,
        train_config=resolved_train_config,
        ref_precompute_time_s=ref_time,
        on_step=on_step,
        checkpoint_dir=cfg.checkpoint_dir,
        save_every_steps=cfg.save_every_steps,
        resume_from=cfg.resume_from,
        max_hours=cfg.max_hours,
        lora_config=lora_config,
    )


def train_simpo(
    model: nn.Module,
    pairs: Sequence[PreferencePair],
    config: Optional[SimPOConfig] = None,
    *,
    on_step: Optional[Callable[[StepMetrics], None]] = None,
    lora_config: Optional[LoRAConfig] = None,
) -> PreferenceTrainResult:
    """Train LoRA adapters with reference-free SimPO."""
    cfg = config if config is not None else SimPOConfig()

    _assert_no_stochastic_grad_checkpoint(model, require_training_mode=False)
    _validate_loss_hyperparams(
        beta=cfg.beta,
        label_smoothing=cfg.label_smoothing,
        gamma=cfg.gamma,
    )
    _validate_loop_config(
        algorithm="simpo",
        pairs=pairs,
        batch_size=cfg.batch_size,
        grad_accum_steps=cfg.grad_accum_steps,
        epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        pad_token_id=cfg.pad_token_id,
        seed=cfg.seed,
        checkpoint_dir=cfg.checkpoint_dir,
        save_every_steps=cfg.save_every_steps,
        max_hours=cfg.max_hours,
    )

    base_model_digest = compute_base_model_digest(model)
    dataset_digest = _compute_dataset_digest(pairs)
    resolved_train_config: dict[str, Any] = {
        "algorithm": "simpo",
        "beta": float(cfg.beta),
        "gamma": float(cfg.gamma),
        "label_smoothing": float(cfg.label_smoothing),
        "learning_rate": float(cfg.learning_rate),
        "weight_decay": float(cfg.weight_decay),
        "max_grad_norm": float(cfg.max_grad_norm),
        "batch_size": int(cfg.batch_size),
        "grad_accum_steps": int(cfg.grad_accum_steps),
        "split_backward": bool(cfg.split_backward),
        "pad_token_id": int(cfg.pad_token_id),
        "seed": int(cfg.seed),
    }

    def _simpo_batch(batch: Sequence[PreferencePair]):
        chosen_seqs = [p.chosen for p in batch]
        rejected_seqs = [p.rejected for p in batch]
        c_toks, c_mask = collate_sequences(chosen_seqs, pad_token_id=cfg.pad_token_id)
        r_toks, r_mask = collate_sequences(rejected_seqs, pad_token_id=cfg.pad_token_id)
        c_span = response_span_from_sequences(chosen_seqs)
        r_span = response_span_from_sequences(rejected_seqs)
        fn = simpo_step_grads_split if cfg.split_backward else simpo_step_grads_joint
        loss, metrics, grads = fn(
            model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            beta=cfg.beta,
            gamma=cfg.gamma,
            label_smoothing=cfg.label_smoothing,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        batch_tokens = sum(p.chosen.total_len + p.rejected.total_len for p in batch)
        return loss, metrics, grads, batch_tokens

    return _run_preference_loop(
        algorithm="simpo",
        model=model,
        pairs=pairs,
        batch_size=cfg.batch_size,
        grad_accum_steps=cfg.grad_accum_steps,
        epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        pad_token_id=cfg.pad_token_id,
        seed=cfg.seed,
        split_backward=cfg.split_backward,
        step_grad_fn=_simpo_batch,
        base_model_digest=base_model_digest,
        dataset_digest=dataset_digest,
        ref_digest=None,
        train_config=resolved_train_config,
        ref_precompute_time_s=0.0,
        on_step=on_step,
        checkpoint_dir=cfg.checkpoint_dir,
        save_every_steps=cfg.save_every_steps,
        resume_from=cfg.resume_from,
        max_hours=cfg.max_hours,
        lora_config=lora_config,
    )
