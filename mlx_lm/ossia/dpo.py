# Copyright © 2026 midopa-dept

"""DPO (offline precomputed ref + RPO + exact chain-rule split) and SimPO trainers.

Key features for 16GB Apple Silicon unified memory:
- Offline DPO precomputes scalar ``(ref_chosen_logp, ref_rejected_logp)`` once
  before training (with optional hash-verified disk caching) -> 0 extra
  reference-model memory and half the per-step forward compute.
- Optional DPO+NLL (RPO) regularization (``rpo_alpha > 0``) adds per-token
  chosen NLL alongside ``chosen_delta`` / ``rejected_delta`` telemetry to
  detect and mitigate likelihood displacement.
- Exact chain-rule split mode (``split_backward=True``) computes the detached
  scalar margin in no-grad mode and runs separate chosen and rejected backward
  passes, matching joint backward gradients while halving peak logits memory.
- Uses response-span-only vocab projection, ``AdamW(..., bias_correction=True)``,
  ``clip_grad_norm``, resumable checkpoints, and ``max_hours`` graceful exit.
"""

from __future__ import annotations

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

from ..tuner.utils import _is_lora_adapter
from .checkpoint import CheckpointState, load_checkpoint, save_checkpoint
from .logprobs import (
    PreferencePair,
    attach_ref_logprobs,
    collate_sequences,
    mean_logprobs,
    precompute_ref_logprobs,
    response_span_from_sequences,
    sequence_logprobs,
)
from .utils import LoRAConfig


@dataclass(slots=True)
class DPOConfig:
    """Hyperparameters for offline DPO / RPO training."""

    beta: float = 0.1
    label_smoothing: float = 0.0
    rpo_alpha: float = 0.0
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
    chosen_delta: float = 0.0
    rejected_delta: float = 0.0
    nll_loss: float = 0.0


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


def _dropout_prob(dropout: Any) -> float:
    if dropout is None:
        return 0.0
    if hasattr(dropout, "p"):
        return float(dropout.p)
    if hasattr(dropout, "_p_1"):
        return float(1.0 - dropout._p_1)
    return 0.0


def _check_split_dropout(model: nn.Module) -> None:
    for name, module in model.named_modules():
        if not _is_lora_adapter(module):
            continue
        p = _dropout_prob(getattr(module, "dropout", None))
        if p > 0.0:
            warnings.warn(
                f"LoRA module '{name}' has dropout={p:.3g} > 0 with split_backward=True; "
                "chain-rule split equivalence assumes deterministic forward passes "
                "(dropout=0.0).",
                RuntimeWarning,
                stacklevel=3,
            )
            break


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

    When ``rpo_alpha > 0.0``, adds ``rpo_alpha * mean(-nll_chosen)`` where
    ``nll_chosen`` uses ``policy_chosen_mean_logps`` (per-token mean log-prob
    on chosen response tokens) when provided, falling back to
    ``policy_chosen_logps``.
    """
    if rpo_alpha < 0.0:
        raise ValueError(f"rpo_alpha must be >= 0.0, got {rpo_alpha}")

    chosen_delta = policy_chosen_logps - ref_chosen_logps
    rejected_delta = policy_rejected_logps - ref_rejected_logps
    chosen_rewards = beta * chosen_delta
    rejected_rewards = beta * rejected_delta
    logits = chosen_rewards - rejected_rewards

    if label_smoothing > 0.0:
        losses = (1.0 - label_smoothing) * nn.softplus(
            -logits
        ) + label_smoothing * nn.softplus(logits)
    else:
        losses = nn.softplus(-logits)

    dpo_loss = mx.mean(losses)
    if policy_chosen_mean_logps is not None:
        nll_loss = mx.mean(-policy_chosen_mean_logps)
    elif rpo_alpha > 0.0:
        nll_loss = mx.mean(-policy_chosen_logps)
    else:
        nll_loss = mx.array(0.0, dtype=mx.float32)

    loss = dpo_loss + rpo_alpha * nll_loss if rpo_alpha > 0.0 else dpo_loss
    metrics = {
        "chosen_reward": mx.mean(chosen_rewards),
        "rejected_reward": mx.mean(rejected_rewards),
        "chosen_delta": mx.mean(chosen_delta),
        "rejected_delta": mx.mean(rejected_delta),
        "margin": mx.mean(logits),
        "accuracy": mx.mean((logits > 0.0).astype(mx.float32)),
        "nll_loss": nll_loss,
    }
    return loss, metrics


def simpo_loss_and_metrics(
    policy_chosen_mean_logps: mx.array,
    policy_rejected_mean_logps: mx.array,
    *,
    beta: float = 2.0,
    gamma: float = 1.0,
    label_smoothing: float = 0.0,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute reference-free SimPO loss and diagnostic reward metrics."""
    chosen_rewards = beta * policy_chosen_mean_logps
    rejected_rewards = beta * policy_rejected_mean_logps
    raw_margin = chosen_rewards - rejected_rewards
    logits = raw_margin - gamma

    if label_smoothing > 0.0:
        losses = (1.0 - label_smoothing) * nn.softplus(
            -logits
        ) + label_smoothing * nn.softplus(logits)
    else:
        losses = nn.softplus(-logits)

    loss = mx.mean(losses)
    zero = mx.array(0.0, dtype=mx.float32)
    metrics = {
        "chosen_reward": mx.mean(chosen_rewards),
        "rejected_reward": mx.mean(rejected_rewards),
        "chosen_delta": zero,
        "rejected_delta": zero,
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
    """Exact chain-rule split DPO / RPO gradient computation (halves peak logits memory).

    Mathematical identity:
        Let z_i = beta * ((logp_w_i - ref_w_i) - (logp_l_i - ref_l_i)).
        L = (1/B) * sum_i [(1 - eps)*softplus(-z_i) + eps*softplus(z_i)]
            + (rpo_alpha/B) * sum_i (-mean_logp_w_i)
        w_i = stop_gradient((1/B) * beta * (sigmoid(-z_i) - eps))
        grad_theta L = grad_theta(-sum_i w_i * logp_w_i - (rpo_alpha/B) * sum_i mean_logp_w_i)
                       + grad_theta(+sum_i w_i * logp_l_i)
    """
    was_training = model.training
    model.eval()
    try:
        pi_w_val, pi_w_mean_val = _seq_scores(
            model,
            chosen_tokens,
            chosen_mask,
            length_normalize=length_normalize,
            response_span=chosen_span,
        )
        mx.eval(pi_w_val, pi_w_mean_val)
        pi_l_val, _ = _seq_scores(
            model,
            rejected_tokens,
            rejected_mask,
            length_normalize=length_normalize,
            response_span=rejected_span,
        )
        mx.eval(pi_l_val)
    finally:
        model.train(was_training)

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
    logits = beta * ((pi_w_val - ref_chosen_logps) - (pi_l_val - ref_rejected_logps))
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

    _, grads_l = nn.value_and_grad(model, rejected_obj)(model)
    grads = tree_map(lambda gw, gl: gw + gl, grads_w, grads_l)
    mx.eval(grads)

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
    """Exact chain-rule split SimPO gradient computation (halves peak logits memory)."""
    was_training = model.training
    model.eval()
    try:
        pi_w_val, _ = _seq_scores(
            model,
            chosen_tokens,
            chosen_mask,
            length_normalize=True,
            response_span=chosen_span,
        )
        mx.eval(pi_w_val)
        pi_l_val, _ = _seq_scores(
            model,
            rejected_tokens,
            rejected_mask,
            length_normalize=True,
            response_span=rejected_span,
        )
        mx.eval(pi_l_val)
    finally:
        model.train(was_training)

    loss, metrics = simpo_loss_and_metrics(
        pi_w_val,
        pi_l_val,
        beta=beta,
        gamma=gamma,
        label_smoothing=label_smoothing,
    )
    logits = beta * (pi_w_val - pi_l_val) - gamma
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

    _, grads_l = nn.value_and_grad(model, rejected_obj)(model)
    grads = tree_map(lambda gw, gl: gw + gl, grads_w, grads_l)
    mx.eval(grads)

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
    ref_precompute_time_s: float = 0.0,
    on_step: Optional[Callable[[StepMetrics], None]] = None,
    checkpoint_dir: Optional[str | Path] = None,
    save_every_steps: int = 0,
    resume_from: Optional[str | Path] = None,
    max_hours: Optional[float] = None,
    lora_config: Optional[LoRAConfig] = None,
) -> PreferenceTrainResult:
    if not pairs:
        raise ValueError(f"{algorithm} requires at least one PreferencePair.")
    if batch_size < 1 or grad_accum_steps < 1:
        raise ValueError("batch_size and grad_accum_steps must be >= 1.")
    if max_hours is not None and max_hours < 0:
        raise ValueError(f"max_hours must be >= 0, got {max_hours}")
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
    already_done = False

    if resume_from is not None:
        ckpt_state = load_checkpoint(
            resume_from, model, optimizer, expected_algorithm=algorithm
        )
        opt_step = ckpt_state.step
        resumed_from_step = ckpt_state.step
        start_epoch = ckpt_state.epoch
        start_sample_index = ckpt_state.sample_index
        total_tokens = ckpt_state.total_tokens
        already_done = ckpt_state.done
        seed = ckpt_state.seed

    rng = random.Random(seed)
    indices = list(range(len(pairs)))

    mx.reset_peak_memory()
    model.train()
    train_t0 = time.perf_counter()
    deadline = train_t0 + max_hours * 3600.0 if max_hours is not None else None

    step_records: list[StepMetrics] = []
    stopped_at_deadline = False

    if already_done or (max_steps is not None and opt_step >= max_steps):
        return PreferenceTrainResult(
            algorithm=algorithm,
            steps=step_records,
            ref_precompute_time_s=ref_precompute_time_s,
            total_time_s=time.perf_counter() - train_t0,
            peak_memory_gb=mx.get_peak_memory() / (1024.0**3),
            total_tokens=total_tokens,
            stopped_at_deadline=False,
            resumed_from_step=resumed_from_step,
        )

    acc_grads: Any = None
    acc_loss = 0.0
    acc_chosen_r = 0.0
    acc_rejected_r = 0.0
    acc_chosen_d = 0.0
    acc_rejected_d = 0.0
    acc_nll = 0.0
    acc_margin = 0.0
    acc_acc = 0.0
    acc_tokens = 0
    acc_count = 0
    step_t0 = time.perf_counter()

    def _save_progress(next_epoch: int, next_sample: int, done: bool) -> None:
        if checkpoint_dir is None:
            return
        save_checkpoint(
            checkpoint_dir,
            model,
            optimizer,
            CheckpointState(
                algorithm=algorithm,
                step=opt_step,
                epoch=next_epoch,
                sample_index=next_sample,
                total_tokens=total_tokens,
                done=done,
                seed=seed,
            ),
            lora_config=lora_config,
        )

    def _flush_step() -> None:
        nonlocal opt_step, acc_grads, acc_loss, acc_chosen_r, acc_rejected_r
        nonlocal acc_chosen_d, acc_rejected_d, acc_nll
        nonlocal acc_margin, acc_acc, acc_tokens, acc_count, step_t0, total_tokens
        if acc_count == 0 or acc_grads is None:
            return
        scale = 1.0 / float(acc_count)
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
            chosen_delta=acc_chosen_d * scale,
            rejected_delta=acc_rejected_d * scale,
            nll_loss=acc_nll * scale,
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
        acc_nll = 0.0
        acc_margin = 0.0
        acc_acc = 0.0
        acc_tokens = 0
        acc_count = 0
        step_t0 = time.perf_counter()

    stop_training = False
    last_next_epoch = start_epoch
    last_next_sample = start_sample_index

    for ep in range(epochs):
        rng.shuffle(indices)
        if ep < start_epoch:
            continue
        begin = start_sample_index if ep == start_epoch else 0
        for start in range(begin, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = [pairs[i] for i in batch_idx]
            loss, metrics, grads, batch_tokens = step_grad_fn(batch)
            mx.eval(loss, metrics, grads)

            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                mx.eval(acc_grads)

            acc_loss += float(loss.item())
            acc_chosen_r += float(metrics["chosen_reward"].item())
            acc_rejected_r += float(metrics["rejected_reward"].item())
            acc_chosen_d += float(metrics["chosen_delta"].item())
            acc_rejected_d += float(metrics["rejected_delta"].item())
            acc_nll += float(metrics["nll_loss"].item())
            acc_margin += float(metrics["margin"].item())
            acc_acc += float(metrics["accuracy"].item())
            acc_tokens += batch_tokens
            acc_count += 1

            next_start = start + batch_size
            if next_start < len(indices):
                last_next_epoch, last_next_sample = ep, next_start
            else:
                last_next_epoch, last_next_sample = ep + 1, 0

            if acc_count >= grad_accum_steps:
                _flush_step()
                has_more = last_next_epoch < epochs and (
                    max_steps is None or opt_step < max_steps
                )
                if max_steps is not None and opt_step >= max_steps:
                    stop_training = True
                    break
                if (
                    deadline is not None
                    and time.perf_counter() >= deadline
                    and has_more
                ):
                    _save_progress(last_next_epoch, last_next_sample, done=False)
                    stopped_at_deadline = True
                    stop_training = True
                    break
                if (
                    save_every_steps > 0
                    and checkpoint_dir is not None
                    and opt_step % save_every_steps == 0
                ):
                    _save_progress(last_next_epoch, last_next_sample, done=not has_more)
        if stop_training:
            break

    if not stop_training and acc_count > 0:
        _flush_step()
        last_next_epoch, last_next_sample = epochs, 0

    if not stopped_at_deadline and checkpoint_dir is not None:
        _save_progress(
            last_next_epoch,
            last_next_sample,
            done=(last_next_epoch >= epochs),
        )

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

    missing_ref = any(
        p.ref_chosen_logp is None or p.ref_rejected_logp is None for p in pairs
    )
    ref_time = 0.0
    working_pairs = list(pairs)
    if missing_ref:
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
        ref_precompute_time_s=0.0,
        on_step=on_step,
        checkpoint_dir=cfg.checkpoint_dir,
        save_every_steps=cfg.save_every_steps,
        resume_from=cfg.resume_from,
        max_hours=cfg.max_hours,
        lora_config=lora_config,
    )
