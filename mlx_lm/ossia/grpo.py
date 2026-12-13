# Copyright © 2026 midopa-dept

"""Verifier-hooked GRPO trainer for Apple Silicon on MLX.

Design highlights:
- Uses ``mlx_lm.generate.batch_generate(..., include_stop_tokens=True)`` so EOS
  tokens and their behavior log-probabilities are preserved on
  ``finish_reason == "stop"`` (preventing length runaway and empty-completion
  ``0/0 NaN`` hazards).
- Pre-fills each prompt prefix once and shares the evaluated KV cache across all
  ``G`` group rollouts.
- Computes zero-extra-memory reference log-probabilities via
  ``mlx_lm.tuner.utils.disable_adapters(model)`` strictly outside
  ``nn.value_and_grad``, materializing only ``[G, L]`` float32 scalars.
- Uses Schulman's unbiased, non-negative ``k3 = exp(delta) - delta - 1 >= 0``
  KL estimator (with ``delta = log pi_ref - log pi_theta`` via ``expm1``).
- Pluggable ``VerifierFn = Callable[[dict[str, Any], str], float]`` interface.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from ..generate import batch_generate
from ..models.cache import KVCache, make_prompt_cache
from ..sample_utils import make_sampler
from ..tuner.utils import disable_adapters
from .data import _get_eos_id_set, encode_prompt
from .logprobs import (
    TokenizedSequence,
    collate_sequences,
    response_span_from_sequences,
    sequence_logprobs,
)

VerifierFn = Callable[[dict[str, Any], str], float]


def json_answer_verifier(sample: dict[str, Any], completion: str) -> float:
    """Deterministic verifier rewarding valid JSON with matching ``answer``.

    Reward tiers:
      - 1.0: pure valid JSON object with exact matching ``answer``
      - 0.6: embedded valid JSON object with matching ``answer``
      - 0.25: valid JSON object (wrong answer)
      - 0.15: embedded valid JSON object (wrong answer)
      - 0.0: invalid JSON
    """
    text = completion.strip()
    expected = sample.get("answer")

    def _matches(obj: Any) -> bool:
        if not isinstance(obj, dict) or "answer" not in obj:
            return False
        got = obj["answer"]
        if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
            return abs(float(got) - float(expected)) < 1e-6
        return str(got).strip().lower() == str(expected).strip().lower()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return 1.0 if _matches(parsed) else 0.25
    except Exception:
        pass

    match = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return 0.6 if _matches(parsed) else 0.15
        except Exception:
            pass
    return 0.0


def arithmetic_verifier(sample: dict[str, Any], completion: str) -> float:
    """Deterministic verifier for ``ANSWER: <int>`` or final numeric answer."""
    expected = str(sample["answer"]).strip()
    text = completion.strip()
    tagged = re.search(r"ANSWER\s*:\s*(-?\d+)", text, flags=re.IGNORECASE)
    if tagged:
        return 1.0 if tagged.group(1) == expected else 0.2
    nums = re.findall(r"-?\d+", text)
    if nums and nums[-1] == expected:
        return 0.5
    return 0.0


def load_verifier(spec: str) -> VerifierFn:
    """Resolve a verifier hook by builtin name or ``module.path:callable``."""
    builtins: dict[str, VerifierFn] = {
        "exact_json": json_answer_verifier,
        "arithmetic": arithmetic_verifier,
    }
    if spec in builtins:
        return builtins[spec]
    if ":" not in spec:
        raise ValueError(
            f"Unknown verifier '{spec}'. Use a builtin "
            f"({', '.join(sorted(builtins))}) or 'module.path:function'."
        )
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    if not callable(fn):
        raise TypeError(f"Verifier '{spec}' is not callable.")
    return fn


@dataclass(slots=True)
class GRPOConfig:
    """Hyperparameters for online verifier-hooked GRPO."""

    group_size: int = 4
    max_completion_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    clip_eps_high: Optional[float] = None
    num_iterations: int = 1
    prompts_per_step: int = 1
    micro_batch_size: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    epochs: int = 1
    max_steps: Optional[int] = None
    scale_rewards: bool = True
    std_eps: float = 1e-6
    adv_eps: float = 1e-8
    prefill_step_size: int = 512
    max_kv_size: Optional[int] = None
    pad_token_id: int = 0
    use_chat_template: bool = True
    system_prompt: Optional[str] = None
    seed: int = 42


@dataclass(slots=True)
class Rollout:
    """Single sampled completion inside a GRPO group."""

    prompt_index: int
    prompt_ids: list[int]
    completion_ids: list[int]
    behavior_logprobs: list[float]
    text: str
    finish_reason: str
    reward: float = 0.0
    advantage: float = 0.0

    @property
    def has_eos(self) -> bool:
        return self.finish_reason == "stop" and len(self.completion_ids) > 0

    def to_tokenized_sequence(self) -> TokenizedSequence:
        return TokenizedSequence(
            tokens=self.prompt_ids + self.completion_ids,
            prompt_len=len(self.prompt_ids),
        )


@dataclass(slots=True)
class GRPOStepMetrics:
    """Per-step GRPO telemetry."""

    step: int
    loss: float
    pg_loss: float
    kl: float
    mean_reward: float
    reward_std: float
    mean_completion_len: float
    eos_rate: float
    grad_norm: float
    rollout_time_s: float
    ref_time_s: float
    update_time_s: float
    step_time_s: float
    generated_tokens: int
    generation_tps: float
    peak_memory_gb: float
    skipped_update: bool = False


@dataclass(slots=True)
class GRPOTrainResult:
    """Summary returned by ``train_grpo``."""

    steps: list[GRPOStepMetrics] = field(default_factory=list)
    total_time_s: float = 0.0
    peak_memory_gb: float = 0.0
    total_generated_tokens: int = 0


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    scale_rewards: bool = True,
    std_eps: float = 1e-6,
    adv_eps: float = 1e-8,
) -> list[float]:
    """Compute group-normalized GRPO advantages with a zero-std guard.

    When every rollout in a group obtains the same reward (``std < std_eps``),
    returns exact zeros so neither ``0 / 0 NaN`` nor floating-point noise occurs.
    """
    n = len(rewards)
    if n == 0:
        return []
    for idx, r in enumerate(rewards):
        if not math.isfinite(r):
            raise ValueError(
                f"Non-finite reward at group index {idx}: {r!r}. "
                "All verifier rewards must be finite numbers."
            )
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(max(var_r, 0.0))
    if std_r < std_eps:
        return [0.0] * n
    if not scale_rewards:
        return [r - mean_r for r in rewards]
    denom = std_r + adv_eps
    return [(r - mean_r) / denom for r in rewards]


def schulman_k3_kl(
    policy_logps: mx.array,
    ref_logps: mx.array,
    *,
    clamp_val: float = 20.0,
) -> mx.array:
    """Schulman's unbiased, non-negative k3 KL estimator: ``exp(d) - d - 1 >= 0``.

    Here ``d = log pi_ref - log pi_theta`` so that ``E_{y ~ pi_theta}[k3] =
    KL(pi_theta || pi_ref) >= 0``. Uses ``mx.expm1(d) - d`` for accuracy near 0.
    """
    delta = mx.clip(ref_logps - policy_logps, -clamp_val, clamp_val)
    return mx.maximum(mx.expm1(delta) - delta, 0.0)


def grpo_sequence_loss(
    policy_token_logps: mx.array,
    old_token_logps: mx.array,
    ref_token_logps: Optional[mx.array],
    response_mask: mx.array,
    advantages: mx.array,
    *,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    clip_eps_high: Optional[float] = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute GRPO clipped surrogate + Schulman k3 KL loss with empty-completion guard.

    Args:
        policy_token_logps: ``[B, L]`` float32 current policy per-token log-probs.
        old_token_logps: ``[B, L]`` float32 behavior/old policy per-token log-probs.
        ref_token_logps: ``[B, L]`` float32 reference per-token log-probs (or ``None``).
        response_mask: ``[B, L]`` binary float32 mask (1.0 on completion tokens, 0.0 else).
        advantages: ``[B]`` float32 group-normalized advantages.

    Returns:
        ``(loss, metrics)`` where empty completions (zero mask sum) contribute
        exact ``0.0`` and never produce ``0 / 0 NaN``.
    """
    mask = response_mask.astype(mx.float32)
    token_counts = mx.sum(mask, axis=-1)
    valid_seq = (token_counts > 0.0).astype(mx.float32)
    num_valid = mx.sum(valid_seq)
    safe_counts = mx.maximum(token_counts, 1.0)
    safe_valid = mx.maximum(num_valid, 1.0)

    log_ratio = mx.clip(
        policy_token_logps - mx.stop_gradient(old_token_logps), -20.0, 20.0
    )
    ratio = mx.exp(log_ratio)
    eps_hi = clip_eps if clip_eps_high is None else clip_eps_high
    adv = mx.stop_gradient(advantages.astype(mx.float32))[:, None]

    surr1 = ratio * adv
    surr2 = mx.clip(ratio, 1.0 - clip_eps, 1.0 + eps_hi) * adv
    pg_tok = -mx.minimum(surr1, surr2)

    if ref_token_logps is not None and kl_beta > 0.0:
        k3_tok = schulman_k3_kl(policy_token_logps, mx.stop_gradient(ref_token_logps))
    else:
        k3_tok = mx.zeros_like(policy_token_logps)

    seq_pg = (mx.sum(pg_tok * mask, axis=-1) / safe_counts) * valid_seq
    seq_kl = (mx.sum(k3_tok * mask, axis=-1) / safe_counts) * valid_seq
    seq_total = seq_pg + kl_beta * seq_kl

    loss = mx.sum(seq_total) / safe_valid
    mean_pg = mx.sum(seq_pg) / safe_valid
    mean_kl = mx.sum(seq_kl) / safe_valid
    clipped = ((ratio < (1.0 - clip_eps)) | (ratio > (1.0 + eps_hi))).astype(mx.float32)
    clip_frac = mx.sum(clipped * mask) / mx.maximum(mx.sum(mask), 1.0)

    return loss, {
        "pg_loss": mean_pg,
        "kl": mean_kl,
        "clip_frac": clip_frac,
        "valid_sequences": num_valid,
    }


def _clone_cache_list(prefix_cache: list[Any]) -> list[Any]:
    """Create lightweight independent cache wrappers sharing evaluated prefix arrays."""
    cloned: list[Any] = []
    for c in prefix_cache:
        if type(c) is KVCache:
            nc = KVCache()
            nc.state = c.state
            cloned.append(nc)
        else:
            cloned.append(copy.deepcopy(c))
    return cloned


def _prefill_shared_prefix(
    model: nn.Module,
    prompt_ids: Sequence[int],
    *,
    prefill_step_size: int = 512,
    max_kv_size: Optional[int] = None,
) -> Optional[list[Any]]:
    """Pre-fill ``prompt_ids[:-1]`` once into a reusable KV cache."""
    if len(prompt_ids) <= 1:
        return None
    cache = make_prompt_cache(model, max_kv_size=max_kv_size)
    prefix = mx.array([list(prompt_ids[:-1])], dtype=mx.int32)
    pos = 0
    total = prefix.shape[1]
    while pos < total:
        end = min(pos + prefill_step_size, total)
        model(prefix[:, pos:end], cache=cache)
        mx.eval([c.state for c in cache])
        pos = end
    return cache


def _decode_completion_text(
    tokenizer: Any,
    completion_ids: Sequence[int],
    eos_ids: set[int],
) -> str:
    """Decode completion tokens cleanly for verifiers (stripping trailing EOS)."""
    ids = list(completion_ids)
    while ids and ids[-1] in eos_ids:
        ids.pop()
    if not ids:
        return ""
    try:
        return str(tokenizer.decode(ids, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(ids))


class _BatchTokenizerAdapter:
    """Ensure ``eos_token_ids`` and ``decode`` satisfy ``batch_generate``."""

    def __init__(self, tokenizer: Any, eos_ids: set[int]):
        self._tokenizer = tokenizer
        self.eos_token_ids = eos_ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(token_ids)))


def generate_group_rollouts(
    model: nn.Module,
    tokenizer: Any,
    prompt_token_batches: Sequence[Sequence[int]],
    *,
    group_size: int = 4,
    max_completion_tokens: int = 128,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prefill_step_size: int = 512,
    max_kv_size: Optional[int] = None,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
) -> tuple[list[Rollout], float]:
    """Generate ``group_size`` rollouts per prompt via ``batch_generate``.

    Uses ``batch_generate(..., include_stop_tokens=True)`` so EOS tokens and
    their behavior log-probabilities are preserved on ``finish_reason == "stop"``,
    and pre-fills each prompt prefix once to share KV caches across the group.

    Returns:
        ``(rollouts, generation_tps)`` ordered by ``(prompt_index, group_member)``.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if max_completion_tokens < 1:
        raise ValueError(
            f"max_completion_tokens must be >= 1, got {max_completion_tokens}"
        )
    if not prompt_token_batches:
        return [], 0.0

    was_training = model.training
    model.eval()

    eos_ids = _get_eos_id_set(tokenizer)
    active_sampler = (
        sampler if sampler is not None else make_sampler(temp=temperature, top_p=top_p)
    )
    batch_tokenizer = (
        tokenizer
        if hasattr(tokenizer, "eos_token_ids")
        else _BatchTokenizerAdapter(tokenizer, eos_ids)
    )

    insert_prompts: list[list[int]] = []
    insert_caches: list[Optional[list[Any]]] = []
    uid_meta: list[tuple[int, list[int]]] = []

    try:
        for p_idx, raw_prompt in enumerate(prompt_token_batches):
            prompt_ids = [int(t) for t in raw_prompt]
            if not prompt_ids:
                raise ValueError(f"Prompt at index {p_idx} is empty.")
            shared_prefix = _prefill_shared_prefix(
                model,
                prompt_ids,
                prefill_step_size=prefill_step_size,
                max_kv_size=max_kv_size,
            )
            for _ in range(group_size):
                if shared_prefix is not None:
                    insert_prompts.append([prompt_ids[-1]])
                    insert_caches.append(_clone_cache_list(shared_prefix))
                else:
                    insert_prompts.append(list(prompt_ids))
                    insert_caches.append(None)
                uid_meta.append((p_idx, prompt_ids))

        total_seqs = len(insert_prompts)
        response = batch_generate(
            model,
            batch_tokenizer,
            insert_prompts,
            prompt_caches=insert_caches,
            max_tokens=max_completion_tokens,
            return_token_ids=True,
            return_logprobs=True,
            include_stop_tokens=True,
            sampler=active_sampler,
            completion_batch_size=max(total_seqs, 8),
            prefill_batch_size=max(total_seqs, 8),
            prefill_step_size=prefill_step_size,
            max_kv_size=max_kv_size,
        )
        gen_tps = float(response.stats.generation_tps)
    finally:
        model.train(was_training)
        mx.clear_cache()

    rollouts: list[Rollout] = []
    for comp_ids, beh_lps, (p_idx, prompt_ids) in zip(
        response.token_ids or [],
        response.logprobs or [],
        uid_meta,
    ):
        ids_int = [int(t) for t in comp_ids]
        lps_float = [float(lp) for lp in beh_lps]
        finish_reason = "stop" if (ids_int and ids_int[-1] in eos_ids) else "length"
        text = _decode_completion_text(tokenizer, ids_int, eos_ids)
        rollouts.append(
            Rollout(
                prompt_index=p_idx,
                prompt_ids=prompt_ids,
                completion_ids=ids_int,
                behavior_logprobs=lps_float,
                text=text,
                finish_reason=finish_reason,
            )
        )
    return rollouts, gen_tps


def _compute_eval_token_logprobs(
    model: nn.Module,
    sequences: Sequence[TokenizedSequence],
    *,
    micro_batch_size: int = 1,
    pad_token_id: int = 0,
    disable_lora: bool = False,
) -> list[mx.array]:
    """Compute detached fp32 per-token masked logprobs outside value_and_grad."""
    was_training = model.training
    model.eval()
    chunks: list[mx.array] = []

    def _run() -> None:
        for start in range(0, len(sequences), micro_batch_size):
            sub = sequences[start : start + micro_batch_size]
            toks, mask = collate_sequences(sub, pad_token_id=pad_token_id)
            masked_lp, _, _ = sequence_logprobs(
                model,
                toks,
                mask,
                response_span=response_span_from_sequences(sub),
            )
            mx.eval(masked_lp)
            chunks.append(masked_lp)

    try:
        if disable_lora:
            with disable_adapters(model):
                _run()
        else:
            _run()
    finally:
        model.train(was_training)
        mx.clear_cache()

    return chunks


def train_grpo(
    model: nn.Module,
    tokenizer: Any,
    dataset: Sequence[dict[str, Any]],
    verifier: VerifierFn,
    config: Optional[GRPOConfig] = None,
    *,
    on_step: Optional[Callable[[GRPOStepMetrics], None]] = None,
) -> GRPOTrainResult:
    """Train LoRA adapters with online verifier-hooked GRPO.

    Each item in ``dataset`` is a dict containing ``"prompt"`` or ``"messages"``
    (plus any ground-truth fields consumed by ``verifier(sample, completion_text)``).
    """
    cfg = config if config is not None else GRPOConfig()
    if not dataset:
        raise ValueError("GRPO dataset must contain at least one prompt record.")
    if cfg.micro_batch_size < 1 or cfg.prompts_per_step < 1 or cfg.num_iterations < 1:
        raise ValueError(
            "micro_batch_size, prompts_per_step, and num_iterations must be >= 1."
        )

    encoded_prompts: list[list[int]] = []
    for idx, sample in enumerate(dataset):
        prompt_field = sample.get("messages", sample.get("prompt"))
        if prompt_field is None:
            raise KeyError(f"GRPO sample {idx} missing 'prompt' or 'messages'.")
        encoded_prompts.append(
            encode_prompt(
                tokenizer,
                prompt_field,
                system_prompt=sample.get("system", cfg.system_prompt),
                use_chat_template=cfg.use_chat_template,
            )
        )

    optimizer = optim.AdamW(
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        bias_correction=True,
    )
    rng = random.Random(cfg.seed)
    mx.random.seed(cfg.seed)
    mx.reset_peak_memory()

    train_t0 = time.perf_counter()
    step_records: list[GRPOStepMetrics] = []
    total_generated_tokens = 0
    opt_step = 0
    indices = list(range(len(dataset)))

    stop_training = False
    for _epoch in range(cfg.epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), cfg.prompts_per_step):
            step_t0 = time.perf_counter()
            batch_idx = indices[start : start + cfg.prompts_per_step]
            batch_samples = [dataset[i] for i in batch_idx]
            batch_prompts = [encoded_prompts[i] for i in batch_idx]

            # 1. Batched rollouts with EOS retention and shared prefix KV cache
            rollout_t0 = time.perf_counter()
            rollouts, gen_tps = generate_group_rollouts(
                model,
                tokenizer,
                batch_prompts,
                group_size=cfg.group_size,
                max_completion_tokens=cfg.max_completion_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                prefill_step_size=cfg.prefill_step_size,
                max_kv_size=cfg.max_kv_size,
            )
            rollout_dt = time.perf_counter() - rollout_t0

            # 2. Score completions with verifier and normalize per group
            all_rewards: list[float] = []
            for p_local_idx, sample in enumerate(batch_samples):
                group = rollouts[
                    p_local_idx * cfg.group_size : (p_local_idx + 1) * cfg.group_size
                ]
                group_rewards: list[float] = []
                for g_idx, r in enumerate(group):
                    rew_val = float(verifier(sample, r.text))
                    if not math.isfinite(rew_val):
                        raise ValueError(
                            f"Verifier returned non-finite reward {rew_val!r} "
                            f"for prompt {batch_idx[p_local_idx]} rollout {g_idx}."
                        )
                    group_rewards.append(rew_val)
                group_advs = compute_group_advantages(
                    group_rewards,
                    scale_rewards=cfg.scale_rewards,
                    std_eps=cfg.std_eps,
                    adv_eps=cfg.adv_eps,
                )
                for r, rew, adv in zip(group, group_rewards, group_advs):
                    r.reward = rew
                    r.advantage = adv
                all_rewards.extend(group_rewards)

            gen_tokens = sum(len(r.completion_ids) for r in rollouts)
            total_generated_tokens += gen_tokens
            mean_reward = sum(all_rewards) / max(len(all_rewards), 1)
            reward_std = math.sqrt(
                sum((r - mean_reward) ** 2 for r in all_rewards)
                / max(len(all_rewards), 1)
            )
            mean_comp_len = gen_tokens / max(len(rollouts), 1)
            eos_rate = sum(1 for r in rollouts if r.has_eos) / max(len(rollouts), 1)

            valid_rollouts = [r for r in rollouts if len(r.completion_ids) > 0]
            if not valid_rollouts:
                opt_step += 1
                step_dt = max(time.perf_counter() - step_t0, 1e-9)
                rec = GRPOStepMetrics(
                    step=opt_step,
                    loss=0.0,
                    pg_loss=0.0,
                    kl=0.0,
                    mean_reward=mean_reward,
                    reward_std=reward_std,
                    mean_completion_len=mean_comp_len,
                    eos_rate=eos_rate,
                    grad_norm=0.0,
                    rollout_time_s=rollout_dt,
                    ref_time_s=0.0,
                    update_time_s=0.0,
                    step_time_s=step_dt,
                    generated_tokens=gen_tokens,
                    generation_tps=gen_tps,
                    peak_memory_gb=mx.get_peak_memory() / (1024.0**3),
                    skipped_update=True,
                )
                step_records.append(rec)
                if on_step is not None:
                    on_step(rec)
                if cfg.max_steps is not None and opt_step >= cfg.max_steps:
                    stop_training = True
                    break
                continue

            seqs = [r.to_tokenized_sequence() for r in valid_rollouts]
            advs = [r.advantage for r in valid_rollouts]

            # 3. Zero-extra-memory reference logprobs outside value_and_grad
            ref_t0 = time.perf_counter()
            if cfg.kl_beta > 0.0:
                ref_lp_chunks = _compute_eval_token_logprobs(
                    model,
                    seqs,
                    micro_batch_size=cfg.micro_batch_size,
                    pad_token_id=cfg.pad_token_id,
                    disable_lora=True,
                )
            else:
                ref_lp_chunks = None

            if cfg.num_iterations > 1:
                old_lp_chunks = _compute_eval_token_logprobs(
                    model,
                    seqs,
                    micro_batch_size=cfg.micro_batch_size,
                    pad_token_id=cfg.pad_token_id,
                    disable_lora=False,
                )
            else:
                old_lp_chunks = None
            ref_dt = time.perf_counter() - ref_t0

            # 4. GRPO policy update(s) with micro-batch gradient accumulation
            upd_t0 = time.perf_counter()
            model.train()
            last_loss = 0.0
            last_pg = 0.0
            last_kl = 0.0
            last_grad_norm = 0.0
            num_valid_total = float(len(seqs))

            for _inner in range(cfg.num_iterations):
                acc_grads: Any = None
                iter_loss = 0.0
                iter_pg = 0.0
                iter_kl = 0.0

                for chunk_idx, c_start in enumerate(
                    range(0, len(seqs), cfg.micro_batch_size)
                ):
                    sub_seqs = seqs[c_start : c_start + cfg.micro_batch_size]
                    sub_advs = mx.array(
                        advs[c_start : c_start + cfg.micro_batch_size],
                        dtype=mx.float32,
                    )
                    sub_toks, sub_mask = collate_sequences(
                        sub_seqs, pad_token_id=cfg.pad_token_id
                    )
                    sub_span = response_span_from_sequences(sub_seqs)
                    sub_ref = (
                        ref_lp_chunks[chunk_idx] if ref_lp_chunks is not None else None
                    )
                    sub_old = (
                        old_lp_chunks[chunk_idx] if old_lp_chunks is not None else None
                    )
                    weight = float(len(sub_seqs)) / num_valid_total
                    metrics_box: dict[str, mx.array] = {}

                    def loss_fn(m: nn.Module) -> mx.array:
                        pi_lp, _, _ = sequence_logprobs(
                            m, sub_toks, sub_mask, response_span=sub_span
                        )
                        old_lp = (
                            sub_old if sub_old is not None else mx.stop_gradient(pi_lp)
                        )
                        loss_val, m_dict = grpo_sequence_loss(
                            pi_lp,
                            old_lp,
                            sub_ref,
                            sub_mask,
                            sub_advs,
                            kl_beta=cfg.kl_beta,
                            clip_eps=cfg.clip_eps,
                            clip_eps_high=cfg.clip_eps_high,
                        )
                        metrics_box.update(m_dict)
                        return loss_val * weight

                    loss_val, grads = nn.value_and_grad(model, loss_fn)(model)
                    mx.eval(loss_val, metrics_box, grads)

                    if acc_grads is None:
                        acc_grads = grads
                    else:
                        acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                        mx.eval(acc_grads)

                    iter_loss += float(loss_val.item())
                    iter_pg += float(metrics_box["pg_loss"].item()) * weight
                    iter_kl += float(metrics_box["kl"].item()) * weight

                clipped_grads, grad_norm = optim.clip_grad_norm(
                    acc_grads, cfg.max_grad_norm
                )
                mx.eval(grad_norm)
                grad_norm_val = float(grad_norm.item())
                if not math.isfinite(grad_norm_val):
                    raise ValueError(
                        f"Non-finite gradient norm ({grad_norm_val!r}) at GRPO "
                        f"step {opt_step + 1}; aborting before optimizer update."
                    )
                optimizer.update(model, clipped_grads)
                mx.eval(model.trainable_parameters(), optimizer.state)
                last_loss = iter_loss
                last_pg = iter_pg
                last_kl = iter_kl
                last_grad_norm = grad_norm_val
                mx.clear_cache()

            upd_dt = time.perf_counter() - upd_t0
            opt_step += 1
            step_dt = max(time.perf_counter() - step_t0, 1e-9)
            rec = GRPOStepMetrics(
                step=opt_step,
                loss=last_loss,
                pg_loss=last_pg,
                kl=last_kl,
                mean_reward=mean_reward,
                reward_std=reward_std,
                mean_completion_len=mean_comp_len,
                eos_rate=eos_rate,
                grad_norm=last_grad_norm,
                rollout_time_s=rollout_dt,
                ref_time_s=ref_dt,
                update_time_s=upd_dt,
                step_time_s=step_dt,
                generated_tokens=gen_tokens,
                generation_tps=gen_tps,
                peak_memory_gb=mx.get_peak_memory() / (1024.0**3),
                skipped_update=False,
            )
            step_records.append(rec)
            if on_step is not None:
                on_step(rec)

            if cfg.max_steps is not None and opt_step >= cfg.max_steps:
                stop_training = True
                break
        if stop_training:
            break

    total_dt = time.perf_counter() - train_t0
    peak_gb = mx.get_peak_memory() / (1024.0**3)
    return GRPOTrainResult(
        steps=step_records,
        total_time_s=total_dt,
        peak_memory_gb=peak_gb,
        total_generated_tokens=total_generated_tokens,
    )
