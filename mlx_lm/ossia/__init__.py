# Copyright © 2026 midopa-dept

"""QLoRA DPO, SimPO, and verifier-hooked GRPO post-training for mlx-lm."""

from typing import Optional

from ..tuner.trainer import grad_checkpoint
from ..tuner.utils import disable_adapters
from .checkpoint import (
    CheckpointState,
    capture_mlx_rng_state,
    load_checkpoint,
    peek_checkpoint,
    restore_mlx_rng_state,
    save_checkpoint,
)
from .data import (
    build_preference_pairs,
    encode_prompt,
    encode_prompt_and_response,
    load_jsonl,
)
from .dpo import (
    DPOConfig,
    PreferenceTrainResult,
    SimPOConfig,
    StepMetrics,
    dpo_loss_and_metrics,
    dpo_step_grads_joint,
    dpo_step_grads_split,
    simpo_loss_and_metrics,
    simpo_step_grads_joint,
    simpo_step_grads_split,
    train_dpo,
    train_simpo,
)
from .grpo import (
    GRPOConfig,
    GRPOStepMetrics,
    GRPOTrainResult,
    Rollout,
    VerifierFn,
    arithmetic_verifier,
    compute_group_advantages,
    generate_group_rollouts,
    grpo_sequence_loss,
    json_answer_verifier,
    load_verifier,
    schulman_k3_kl,
    train_grpo,
)
from .logprobs import (
    PreferencePair,
    TokenizedSequence,
    attach_ref_logprobs,
    build_response_mask,
    collate_sequences,
    compute_base_model_digest,
    compute_model_ref_fingerprint,
    compute_ref_cache_hash,
    load_ref_logprobs_cache,
    mean_logprobs,
    per_token_logprobs_from_logits,
    precompute_ref_logprobs,
    response_span_from_sequences,
    save_ref_logprobs_cache,
    sequence_logprobs,
    split_backbone_and_head,
)
from .utils import (
    LoRAConfig,
    apply_lora,
    apply_memory_guard,
    count_parameters,
    enable_grad_checkpoint,
    load_quantized_model,
    restore_memory_guard,
    sanitize_model_path,
    save_adapter,
)


def main(argv: Optional[list[str]] = None) -> int:
    from .cli import main as _cli_main

    return _cli_main(argv)


__all__ = [
    "CheckpointState",
    "DPOConfig",
    "GRPOConfig",
    "GRPOStepMetrics",
    "GRPOTrainResult",
    "LoRAConfig",
    "PreferencePair",
    "PreferenceTrainResult",
    "Rollout",
    "SimPOConfig",
    "StepMetrics",
    "TokenizedSequence",
    "VerifierFn",
    "apply_lora",
    "apply_memory_guard",
    "arithmetic_verifier",
    "attach_ref_logprobs",
    "build_preference_pairs",
    "build_response_mask",
    "capture_mlx_rng_state",
    "collate_sequences",
    "compute_base_model_digest",
    "compute_group_advantages",
    "compute_model_ref_fingerprint",
    "compute_ref_cache_hash",
    "count_parameters",
    "disable_adapters",
    "dpo_loss_and_metrics",
    "dpo_step_grads_joint",
    "dpo_step_grads_split",
    "enable_grad_checkpoint",
    "encode_prompt",
    "encode_prompt_and_response",
    "generate_group_rollouts",
    "grad_checkpoint",
    "grpo_sequence_loss",
    "json_answer_verifier",
    "load_checkpoint",
    "load_jsonl",
    "load_quantized_model",
    "load_ref_logprobs_cache",
    "load_verifier",
    "main",
    "mean_logprobs",
    "peek_checkpoint",
    "per_token_logprobs_from_logits",
    "precompute_ref_logprobs",
    "response_span_from_sequences",
    "restore_memory_guard",
    "restore_mlx_rng_state",
    "sanitize_model_path",
    "save_adapter",
    "save_checkpoint",
    "save_ref_logprobs_cache",
    "schulman_k3_kl",
    "sequence_logprobs",
    "simpo_loss_and_metrics",
    "simpo_step_grads_joint",
    "simpo_step_grads_split",
    "split_backbone_and_head",
    "train_dpo",
    "train_grpo",
    "train_simpo",
]
