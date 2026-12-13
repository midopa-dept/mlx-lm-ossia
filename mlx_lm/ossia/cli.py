# Copyright © 2026 midopa-dept

"""Command-line entrypoints for DPO, SimPO, GRPO, and offline smoke checks."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
from mlx.utils import tree_flatten

from ..generate import generate
from ..tuner.utils import _is_adapter_param_name
from ..utils import load
from .data import build_preference_pairs, load_jsonl
from .dpo import DPOConfig, SimPOConfig, StepMetrics, train_dpo, train_simpo
from .grpo import (
    GRPOConfig,
    GRPOStepMetrics,
    json_answer_verifier,
    load_verifier,
    train_grpo,
)
from .utils import (
    LoRAConfig,
    apply_lora,
    apply_memory_guard,
    count_parameters,
    enable_grad_checkpoint,
    load_quantized_model,
    restore_memory_guard,
    save_adapter,
)


def _synthetic_preference_records() -> list[dict[str, Any]]:
    """Deterministic preference pairs for offline smoke verification."""
    sys_msg = "Answer the math question concisely."
    items = [
        ("Compute 17 + 25.", "VAL=42;PARITY=EVEN;OK=1", "17 + 25 = 42."),
        ("Compute 9 * 8.", "VAL=72;PARITY=EVEN;OK=1", "9 * 8 = 72."),
        ("Compute 100 - 37.", "VAL=63;PARITY=ODD;OK=1", "100 - 37 = 63."),
        ("Compute 144 / 12.", "VAL=12;PARITY=EVEN;OK=1", "144 / 12 = 12."),
        ("Compute 15 + 29.", "VAL=44;PARITY=EVEN;OK=1", "15 + 29 = 44."),
        ("Compute 7 * 13.", "VAL=91;PARITY=ODD;OK=1", "7 * 13 = 91."),
        ("Compute 81 - 19.", "VAL=62;PARITY=EVEN;OK=1", "81 - 19 = 62."),
        ("Compute 6 * 11.", "VAL=66;PARITY=EVEN;OK=1", "6 * 11 = 66."),
        ("Compute 23 + 38.", "VAL=61;PARITY=ODD;OK=1", "23 + 38 = 61."),
        ("Compute 12 * 12.", "VAL=144;PARITY=EVEN;OK=1", "12 * 12 = 144."),
        ("Compute 95 - 28.", "VAL=67;PARITY=ODD;OK=1", "95 - 28 = 67."),
        ("Compute 84 / 7.", "VAL=12;PARITY=EVEN;OK=1", "84 / 7 = 12."),
    ]
    return [
        {"system": sys_msg, "prompt": q, "chosen": c, "rejected": r}
        for q, c, r in items
    ]


def _synthetic_grpo_records() -> list[dict[str, Any]]:
    """Deterministic arithmetic + strict JSON prompts for GRPO smoke tests."""
    sys_msg = (
        "Compute the exact integer answer. Return ONLY a JSON object with "
        'key "answer", e.g. {"answer": 123}.'
    )
    problems = [
        ("What is 27 * 14?", 378),
        ("What is 189 + 247?", 436),
        ("What is 19 * 17?", 323),
        ("What is 512 - 187?", 325),
        ("What is 23 * 16?", 368),
        ("What is 346 + 289?", 635),
        ("What is 29 * 13?", 377),
        ("What is 604 - 238?", 366),
    ]
    return [{"system": sys_msg, "prompt": q, "answer": ans} for q, ans in problems]


def _add_common_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="Local model path or HF repo")
    p.add_argument("--output", required=True, help="Output directory for saved adapter")
    p.add_argument(
        "--bits",
        type=int,
        default=4,
        help="In-memory quantization bits (0 disables)",
    )
    p.add_argument(
        "--group-size-quant", type=int, default=64, help="Quantization group size"
    )
    p.add_argument("--rank", type=int, default=16, help="LoRA rank")
    p.add_argument(
        "--lora-scale", type=float, default=2.0, help="LoRA scale (default: 2.0)"
    )
    p.add_argument(
        "--num-layers", type=int, default=-1, help="LoRA num_layers (-1 = all)"
    )
    p.add_argument(
        "--grad-checkpoint",
        action="store_true",
        default=True,
        help="Enable cache-aware gradient checkpointing",
    )
    p.add_argument("--no-grad-checkpoint", action="store_false", dest="grad_checkpoint")
    p.add_argument(
        "--cache-limit-gb",
        type=float,
        default=1.0,
        help="Cap MLX buffer cache in decimal GB (1e9 bytes, default: 1.0) and disable wired memory",
    )
    p.add_argument(
        "--no-memory-guard",
        action="store_true",
        help="Disable MLX buffer cache and wired memory limits",
    )
    p.add_argument("--seed", type=int, default=42)


@contextlib.contextmanager
def _memory_guard_scope(args: argparse.Namespace):
    guard_state: Optional[dict[str, Any]] = None
    if not getattr(args, "no_memory_guard", False):
        guard_state = apply_memory_guard(
            cache_limit_gb=args.cache_limit_gb, wired_limit_mb=0
        )
    try:
        yield guard_state
    finally:
        if guard_state is not None:
            restore_memory_guard(guard_state)


def _same_inode(a: Path, b: Path) -> bool:
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _paths_overlap(a: Path, b: Path) -> bool:
    if _same_inode(a, b):
        return True
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _export_aliases_dir(export_files: tuple[Path, ...], protected_dir: Path) -> bool:
    for ef in export_files:
        if _paths_overlap(ef, protected_dir):
            return True
        if ef.exists() and protected_dir.is_dir():
            try:
                for candidate in protected_dir.iterdir():
                    if candidate.is_file() and _same_inode(ef, candidate):
                        return True
            except OSError:
                pass
    return False


def _collect_resume_paths(resume_from: str | Path) -> list[Path]:
    root = Path(resume_from)
    paths = [root]
    latest_path = root / "LATEST"
    if latest_path.is_file() and not latest_path.is_symlink():
        try:
            raw = json.loads(latest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
            raw = None
        if isinstance(raw, dict):
            gen_name = raw.get("generation")
            if (
                isinstance(gen_name, str)
                and gen_name
                and Path(gen_name).name == gen_name
                and gen_name not in (".", "..")
            ):
                paths.append(root / gen_name)
    return paths


def _validate_cli_checkpoint_and_paths(args: argparse.Namespace) -> None:
    max_hours = getattr(args, "max_hours", None)
    save_every = getattr(args, "save_every_steps", 0)
    ckpt_dir = getattr(args, "checkpoint_dir", None)
    resume_from = getattr(args, "resume_from", None)
    ref_cache = getattr(args, "ref_cache", None)

    if max_hours is not None:
        if not math.isfinite(max_hours) or max_hours < 0.0:
            raise ValueError(
                f"--max-hours must be a finite number >= 0, got {max_hours!r}"
            )
    if save_every < 0:
        raise ValueError(f"--save-every-steps must be >= 0, got {save_every!r}")
    if (max_hours is not None or save_every > 0) and ckpt_dir is None:
        raise ValueError(
            "--checkpoint-dir is required when --max-hours or --save-every-steps is specified."
        )

    out_path = Path(args.output)
    export_files = (
        out_path / "adapters.safetensors",
        out_path / "adapter_config.json",
    )

    if ckpt_dir is not None:
        ckpt_path = Path(ckpt_dir)
        if _paths_overlap(out_path, ckpt_path) or _export_aliases_dir(
            export_files, ckpt_path
        ):
            raise ValueError(
                "--output and --checkpoint-dir must be disjoint directories "
                f"(got output={args.output!r}, checkpoint_dir={ckpt_dir!r})."
            )

    resume_paths = _collect_resume_paths(resume_from) if resume_from is not None else []
    for rp in resume_paths:
        if _paths_overlap(out_path, rp) or _export_aliases_dir(export_files, rp):
            raise ValueError(
                "--output must not overlap with --resume-from or its checkpoint "
                f"generation (got output={args.output!r}, resume_from={resume_from!r})."
            )

    if ref_cache is not None:
        ref_path = Path(ref_cache)
        if _paths_overlap(out_path, ref_path):
            raise ValueError(
                "--ref-cache must not overlap with --output "
                f"(got ref_cache={ref_cache!r}, output={args.output!r})."
            )
        if ckpt_dir is not None and _paths_overlap(Path(ckpt_dir), ref_path):
            raise ValueError(
                "--ref-cache must not overlap with --checkpoint-dir "
                f"(got ref_cache={ref_cache!r}, checkpoint_dir={ckpt_dir!r})."
            )
        for rp in resume_paths:
            if _paths_overlap(rp, ref_path):
                raise ValueError(
                    "--ref-cache must not overlap with --resume-from "
                    f"(got ref_cache={ref_cache!r}, resume_from={resume_from!r})."
                )


def _cmd_dpo(args: argparse.Namespace) -> int:
    _validate_cli_checkpoint_and_paths(args)
    with _memory_guard_scope(args):
        bits = None if args.bits == 0 else args.bits
        model, tokenizer, _ = load_quantized_model(
            args.model, bits=bits, group_size=args.group_size_quant
        )
        lora_cfg = LoRAConfig(
            rank=args.rank,
            scale=args.lora_scale,
            dropout=0.0,
            num_layers=args.num_layers,
        )
        mx.random.seed(args.seed)
        apply_lora(model, lora_cfg)
        if args.grad_checkpoint:
            enable_grad_checkpoint(model)

        records = load_jsonl(args.data)
        pairs = build_preference_pairs(records, tokenizer, max_seq_len=args.max_seq_len)
        cfg = DPOConfig(
            beta=args.beta,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            epochs=args.epochs,
            max_steps=args.max_steps,
            split_backward=not args.no_split_backward,
            seed=args.seed,
            rpo_alpha=args.rpo_alpha,
            ref_cache_path=args.ref_cache,
            checkpoint_dir=args.checkpoint_dir,
            save_every_steps=args.save_every_steps,
            resume_from=args.resume_from,
            max_hours=args.max_hours,
        )

        def _log(m: StepMetrics) -> None:
            dc = f"{m.chosen_delta:+.2f}" if m.chosen_delta is not None else "N/A"
            dr = f"{m.rejected_delta:+.2f}" if m.rejected_delta is not None else "N/A"
            print(
                f"[dpo step {m.step:03d}] loss={m.loss:.4f} margin={m.margin:+.4f} "
                f"dc={dc} dr={dr} "
                f"acc={m.accuracy:.2f} gnorm={m.grad_norm:.3f} tok/s={m.tokens_per_s:.1f} "
                f"peak={m.peak_memory_gb:.3f}GiB"
            )

        res = train_dpo(model, pairs, cfg, on_step=_log, lora_config=lora_cfg)
        save_adapter(
            model,
            args.output,
            lora_cfg,
            extra_config={"trainer": "dpo", "model_path": str(args.model)},
        )
        global_step = res.steps[-1].step if res.steps else res.resumed_from_step
        tag = "dpo paused" if res.stopped_at_deadline else "dpo done"
        print(
            f"[{tag}] exit_reason={res.exit_reason} step={global_step} "
            f"new_steps={len(res.steps)} resumed_gen={res.resumed_generation or 'none'} "
            f"saved_gen={res.saved_generation or 'none'} "
            f"init_loss={res.initial_loss:.4f} final_loss={res.final_loss:.4f} "
            f"final_margin={res.final_margin:+.4f} peak={res.peak_memory_gb:.3f}GiB "
            f"ref_precompute={res.ref_precompute_time_s:.2f}s "
            f"train={res.total_time_s:.2f}s saved={args.output}"
        )
        return 0


def _cmd_simpo(args: argparse.Namespace) -> int:
    _validate_cli_checkpoint_and_paths(args)
    with _memory_guard_scope(args):
        bits = None if args.bits == 0 else args.bits
        model, tokenizer, _ = load_quantized_model(
            args.model, bits=bits, group_size=args.group_size_quant
        )
        lora_cfg = LoRAConfig(
            rank=args.rank,
            scale=args.lora_scale,
            dropout=0.0,
            num_layers=args.num_layers,
        )
        mx.random.seed(args.seed)
        apply_lora(model, lora_cfg)
        if args.grad_checkpoint:
            enable_grad_checkpoint(model)

        records = load_jsonl(args.data)
        pairs = build_preference_pairs(records, tokenizer, max_seq_len=args.max_seq_len)
        cfg = SimPOConfig(
            beta=args.beta,
            gamma=args.gamma,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            epochs=args.epochs,
            max_steps=args.max_steps,
            split_backward=not args.no_split_backward,
            seed=args.seed,
            checkpoint_dir=args.checkpoint_dir,
            save_every_steps=args.save_every_steps,
            resume_from=args.resume_from,
            max_hours=args.max_hours,
        )

        def _log(m: StepMetrics) -> None:
            print(
                f"[simpo step {m.step:03d}] loss={m.loss:.4f} margin={m.margin:+.4f} "
                f"acc={m.accuracy:.2f} gnorm={m.grad_norm:.3f} tok/s={m.tokens_per_s:.1f} "
                f"peak={m.peak_memory_gb:.3f}GiB"
            )

        res = train_simpo(model, pairs, cfg, on_step=_log, lora_config=lora_cfg)
        save_adapter(
            model,
            args.output,
            lora_cfg,
            extra_config={"trainer": "simpo", "model_path": str(args.model)},
        )
        global_step = res.steps[-1].step if res.steps else res.resumed_from_step
        tag = "simpo paused" if res.stopped_at_deadline else "simpo done"
        print(
            f"[{tag}] exit_reason={res.exit_reason} step={global_step} "
            f"new_steps={len(res.steps)} resumed_gen={res.resumed_generation or 'none'} "
            f"saved_gen={res.saved_generation or 'none'} "
            f"init_loss={res.initial_loss:.4f} final_loss={res.final_loss:.4f} "
            f"final_margin={res.final_margin:+.4f} peak={res.peak_memory_gb:.3f}GiB "
            f"train={res.total_time_s:.2f}s saved={args.output}"
        )
        return 0


def _cmd_grpo(args: argparse.Namespace) -> int:
    with _memory_guard_scope(args):
        bits = None if args.bits == 0 else args.bits
        model, tokenizer, _ = load_quantized_model(
            args.model, bits=bits, group_size=args.group_size_quant
        )
        lora_cfg = LoRAConfig(
            rank=args.rank,
            scale=args.lora_scale,
            dropout=0.0,
            num_layers=args.num_layers,
        )
        mx.random.seed(args.seed)
        apply_lora(model, lora_cfg)
        if args.grad_checkpoint:
            enable_grad_checkpoint(model)

        records = load_jsonl(args.data)
        verifier = load_verifier(args.verifier)
        cfg = GRPOConfig(
            group_size=args.group_size,
            max_completion_tokens=args.max_completion_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            kl_beta=args.kl_beta,
            clip_eps=args.clip_eps,
            num_iterations=args.num_iterations,
            prompts_per_step=args.prompts_per_step,
            micro_batch_size=args.micro_batch_size,
            learning_rate=args.lr,
            epochs=args.epochs,
            max_steps=args.max_steps,
            seed=args.seed,
        )

        def _log(m: GRPOStepMetrics) -> None:
            print(
                f"[grpo step {m.step:03d}] loss={m.loss:+.4f} pg={m.pg_loss:+.4f} "
                f"kl={m.kl:.5f} rew={m.mean_reward:.3f}±{m.reward_std:.3f} "
                f"len={m.mean_completion_len:.1f} eos={m.eos_rate:.2f} "
                f"gnorm={m.grad_norm:.3f} gen={m.generation_tps:.1f}tok/s "
                f"peak={m.peak_memory_gb:.3f}GiB"
            )

        res = train_grpo(model, tokenizer, records, verifier, cfg, on_step=_log)
        save_adapter(
            model,
            args.output,
            lora_cfg,
            extra_config={"trainer": "grpo", "model_path": str(args.model)},
        )
        print(
            f"[grpo done] steps={len(res.steps)} gen_tokens={res.total_generated_tokens} "
            f"peak={res.peak_memory_gb:.3f}GiB total={res.total_time_s:.2f}s saved={args.output}"
        )
        return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    """Run offline end-to-end DPO, SimPO, GRPO, and adapter reload smoke tests."""
    with _memory_guard_scope(args):
        return _run_smoke(args)


def _run_smoke(args: argparse.Namespace) -> int:
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    bits = None if args.bits == 0 else args.bits
    lora_cfg = LoRAConfig(
        rank=args.rank,
        scale=args.lora_scale,
        dropout=0.0,
        num_layers=args.num_layers,
    )
    summary: dict[str, Any] = {
        "model": str(args.model),
        "bits": bits,
        "lora": lora_cfg.to_mlx_lm_dict(),
        "device": mx.device_info(),
    }

    # --- Test A: Offline DPO ---
    print("=== Test A: Offline DPO ===")
    model, tokenizer, _ = load_quantized_model(
        args.model, bits=bits, group_size=args.group_size_quant
    )
    mx.random.seed(args.seed)
    apply_lora(model, lora_cfg)
    trainable, total = count_parameters(model)
    summary["trainable_params"] = trainable
    summary["total_params"] = total
    if args.grad_checkpoint:
        enable_grad_checkpoint(model)
    dpo_pairs = build_preference_pairs(
        _synthetic_preference_records(), tokenizer, max_seq_len=256
    )
    dpo_cfg = DPOConfig(
        beta=0.1,
        learning_rate=1e-4,
        batch_size=1,
        grad_accum_steps=1,
        epochs=2,
        max_steps=args.dpo_steps,
        split_backward=True,
        seed=args.seed,
    )
    dpo_res = train_dpo(
        model,
        dpo_pairs,
        dpo_cfg,
        on_step=lambda m: print(
            f"  [dpo {m.step:02d}] loss={m.loss:.4f} margin={m.margin:+.4f} "
            f"acc={m.accuracy:.2f} gnorm={m.grad_norm:.3f} tok/s={m.tokens_per_s:.1f} "
            f"peak={m.peak_memory_gb:.3f}GiB"
        ),
    )
    dpo_dir = save_adapter(
        model,
        out_root / "dpo_adapter",
        lora_cfg,
        extra_config={"trainer": "dpo", "model_path": str(args.model)},
    )
    summary["dpo"] = {
        "steps": len(dpo_res.steps),
        "initial_loss": dpo_res.initial_loss,
        "final_loss": dpo_res.final_loss,
        "initial_margin": dpo_res.initial_margin,
        "final_margin": dpo_res.final_margin,
        "ref_precompute_time_s": dpo_res.ref_precompute_time_s,
        "total_time_s": dpo_res.total_time_s,
        "total_tokens": dpo_res.total_tokens,
        "avg_tokens_per_s": dpo_res.total_tokens / max(dpo_res.total_time_s, 1e-9),
        "peak_memory_gb": dpo_res.peak_memory_gb,
        "adapter_path": str(dpo_dir),
        "trajectory": [
            {
                "step": s.step,
                "loss": s.loss,
                "margin": s.margin,
                "accuracy": s.accuracy,
                "grad_norm": s.grad_norm,
                "tokens_per_s": s.tokens_per_s,
            }
            for s in dpo_res.steps
        ],
    }
    del model
    mx.clear_cache()

    # --- Test B: Offline SimPO ---
    print("\n=== Test B: Offline SimPO ===")
    model, tokenizer, _ = load_quantized_model(
        args.model, bits=bits, group_size=args.group_size_quant
    )
    mx.random.seed(args.seed)
    apply_lora(model, lora_cfg)
    if args.grad_checkpoint:
        enable_grad_checkpoint(model)
    simpo_pairs = build_preference_pairs(
        _synthetic_preference_records(), tokenizer, max_seq_len=256
    )
    simpo_cfg = SimPOConfig(
        beta=2.0,
        gamma=1.0,
        learning_rate=1e-4,
        batch_size=1,
        grad_accum_steps=1,
        epochs=2,
        max_steps=args.simpo_steps,
        split_backward=True,
        seed=args.seed,
    )
    simpo_res = train_simpo(
        model,
        simpo_pairs,
        simpo_cfg,
        on_step=lambda m: print(
            f"  [simpo {m.step:02d}] loss={m.loss:.4f} margin={m.margin:+.4f} "
            f"acc={m.accuracy:.2f} gnorm={m.grad_norm:.3f} tok/s={m.tokens_per_s:.1f} "
            f"peak={m.peak_memory_gb:.3f}GiB"
        ),
    )
    simpo_dir = save_adapter(
        model,
        out_root / "simpo_adapter",
        lora_cfg,
        extra_config={"trainer": "simpo", "model_path": str(args.model)},
    )
    summary["simpo"] = {
        "steps": len(simpo_res.steps),
        "initial_loss": simpo_res.initial_loss,
        "final_loss": simpo_res.final_loss,
        "initial_margin": simpo_res.initial_margin,
        "final_margin": simpo_res.final_margin,
        "total_time_s": simpo_res.total_time_s,
        "total_tokens": simpo_res.total_tokens,
        "avg_tokens_per_s": simpo_res.total_tokens / max(simpo_res.total_time_s, 1e-9),
        "peak_memory_gb": simpo_res.peak_memory_gb,
        "adapter_path": str(simpo_dir),
        "trajectory": [
            {
                "step": s.step,
                "loss": s.loss,
                "margin": s.margin,
                "accuracy": s.accuracy,
                "grad_norm": s.grad_norm,
                "tokens_per_s": s.tokens_per_s,
            }
            for s in simpo_res.steps
        ],
    }
    del model
    mx.clear_cache()

    # --- Test C: Offline GRPO ---
    print("\n=== Test C: Offline GRPO ===")
    model, tokenizer, _ = load_quantized_model(
        args.model, bits=bits, group_size=args.group_size_quant
    )
    mx.random.seed(args.seed)
    apply_lora(model, lora_cfg)
    if args.grad_checkpoint:
        enable_grad_checkpoint(model)
    grpo_records = _synthetic_grpo_records()[: args.grpo_prompts]
    grpo_cfg = GRPOConfig(
        group_size=args.grpo_group_size,
        max_completion_tokens=args.grpo_max_tokens,
        temperature=1.0,
        top_p=0.95,
        kl_beta=0.04,
        clip_eps=0.2,
        num_iterations=1,
        prompts_per_step=1,
        micro_batch_size=1,
        learning_rate=5e-5,
        epochs=1,
        max_steps=args.grpo_prompts,
        seed=args.seed,
    )
    grpo_res = train_grpo(
        model,
        tokenizer,
        grpo_records,
        json_answer_verifier,
        grpo_cfg,
        on_step=lambda m: print(
            f"  [grpo {m.step:02d}] loss={m.loss:+.4f} pg={m.pg_loss:+.4f} "
            f"kl={m.kl:.5f} rew={m.mean_reward:.3f}±{m.reward_std:.3f} "
            f"len={m.mean_completion_len:.1f} eos={m.eos_rate:.2f} "
            f"gnorm={m.grad_norm:.3f} gen={m.generation_tps:.1f}tok/s "
            f"peak={m.peak_memory_gb:.3f}GiB"
        ),
    )
    grpo_dir = save_adapter(
        model,
        out_root / "grpo_adapter",
        lora_cfg,
        extra_config={"trainer": "grpo", "model_path": str(args.model)},
    )
    summary["grpo"] = {
        "steps": len(grpo_res.steps),
        "group_size": grpo_cfg.group_size,
        "total_generated_tokens": grpo_res.total_generated_tokens,
        "total_time_s": grpo_res.total_time_s,
        "peak_memory_gb": grpo_res.peak_memory_gb,
        "min_kl": min((s.kl for s in grpo_res.steps), default=0.0),
        "max_kl": max((s.kl for s in grpo_res.steps), default=0.0),
        "mean_reward_overall": sum(s.mean_reward for s in grpo_res.steps)
        / max(len(grpo_res.steps), 1),
        "mean_eos_rate": sum(s.eos_rate for s in grpo_res.steps)
        / max(len(grpo_res.steps), 1),
        "nonzero_grad_steps": sum(1 for s in grpo_res.steps if s.grad_norm > 0.0),
        "adapter_path": str(grpo_dir),
        "trajectory": [
            {
                "step": s.step,
                "loss": s.loss,
                "pg_loss": s.pg_loss,
                "kl": s.kl,
                "mean_reward": s.mean_reward,
                "reward_std": s.reward_std,
                "mean_completion_len": s.mean_completion_len,
                "eos_rate": s.eos_rate,
                "grad_norm": s.grad_norm,
                "generation_tps": s.generation_tps,
                "rollout_time_s": s.rollout_time_s,
                "ref_time_s": s.ref_time_s,
                "update_time_s": s.update_time_s,
            }
            for s in grpo_res.steps
        ],
    }
    del model
    mx.clear_cache()

    # --- Test D: Adapter reload via native mlx_lm.load(..., adapter_path=...) ---
    print("\n=== Test D: Adapter Reload Verification via mlx_lm.load ===")
    reload_t0 = time.perf_counter()
    reloaded_model, reloaded_tok = load(str(args.model), adapter_path=str(grpo_dir))

    lora_b_max = max(
        float(mx.max(mx.abs(v)).item())
        for k, v in tree_flatten(reloaded_model.parameters())
        if _is_adapter_param_name(k, ("lora_b",))
    )
    prompt_str = reloaded_tok.apply_chat_template(
        [
            {"role": "system", "content": grpo_records[0]["system"]},
            {"role": "user", "content": grpo_records[0]["prompt"]},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    sample_output = generate(
        reloaded_model,
        reloaded_tok,
        prompt=prompt_str,
        max_tokens=32,
        verbose=False,
    )
    reload_dt = time.perf_counter() - reload_t0
    print(
        f"  [reload OK] time={reload_dt:.2f}s max|lora_b|={lora_b_max:.6f} "
        f"output={sample_output!r}"
    )
    summary["reload_check"] = {
        "adapter_path": str(grpo_dir),
        "ok": True,
        "time_s": reload_dt,
        "max_abs_lora_b": lora_b_max,
        "sample_prompt": grpo_records[0]["prompt"],
        "sample_output": sample_output,
    }
    del reloaded_model
    mx.clear_cache()

    summary_path = out_root / "smoke_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[smoke complete] summary written to {summary_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx_lm.ossia",
        description="QLoRA DPO, SimPO, and verifier-hooked GRPO post-training on MLX",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dpo = sub.add_parser("dpo", help="Train LoRA adapter with offline DPO / RPO")
    _add_common_model_args(p_dpo)
    p_dpo.add_argument("--data", required=True, help="JSONL preference dataset")
    p_dpo.add_argument("--beta", type=float, default=0.1)
    p_dpo.add_argument(
        "--rpo-alpha",
        type=float,
        default=0.0,
        help="Weight on chosen per-token NLL loss (0.0 = standard DPO, >0 = RPO)",
    )
    p_dpo.add_argument("--lr", type=float, default=5e-5)
    p_dpo.add_argument("--batch-size", type=int, default=1)
    p_dpo.add_argument("--grad-accum", type=int, default=1)
    p_dpo.add_argument("--epochs", type=int, default=1)
    p_dpo.add_argument("--max-steps", type=int, default=None)
    p_dpo.add_argument("--max-seq-len", type=int, default=1024)
    p_dpo.add_argument("--no-split-backward", action="store_true")
    p_dpo.add_argument(
        "--ref-cache",
        default=None,
        help="Optional path to hash-verified reference log-prob cache JSON",
    )
    p_dpo.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Optional directory for resumable training checkpoints",
    )
    p_dpo.add_argument(
        "--save-every-steps",
        type=int,
        default=0,
        help="Save resumable checkpoint every N steps (0 disables periodic saves)",
    )
    p_dpo.add_argument(
        "--resume-from",
        default=None,
        help="Resume training state from an existing checkpoint directory",
    )
    p_dpo.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Soft training-loop wall-clock deadline in hours (requires --checkpoint-dir)",
    )
    p_dpo.set_defaults(func=_cmd_dpo)

    p_simpo = sub.add_parser(
        "simpo", help="Train LoRA adapter with reference-free SimPO"
    )
    _add_common_model_args(p_simpo)
    p_simpo.add_argument("--data", required=True, help="JSONL preference dataset")
    p_simpo.add_argument("--beta", type=float, default=2.0)
    p_simpo.add_argument("--gamma", type=float, default=1.0)
    p_simpo.add_argument("--lr", type=float, default=5e-5)
    p_simpo.add_argument("--batch-size", type=int, default=1)
    p_simpo.add_argument("--grad-accum", type=int, default=1)
    p_simpo.add_argument("--epochs", type=int, default=1)
    p_simpo.add_argument("--max-steps", type=int, default=None)
    p_simpo.add_argument("--max-seq-len", type=int, default=1024)
    p_simpo.add_argument("--no-split-backward", action="store_true")
    p_simpo.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Optional directory for resumable training checkpoints",
    )
    p_simpo.add_argument(
        "--save-every-steps",
        type=int,
        default=0,
        help="Save resumable checkpoint every N steps (0 disables periodic saves)",
    )
    p_simpo.add_argument(
        "--resume-from",
        default=None,
        help="Resume training state from an existing checkpoint directory",
    )
    p_simpo.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Soft training-loop wall-clock deadline in hours (requires --checkpoint-dir)",
    )
    p_simpo.set_defaults(func=_cmd_simpo)

    p_grpo = sub.add_parser("grpo", help="Train LoRA adapter with verifier-hooked GRPO")
    _add_common_model_args(p_grpo)
    p_grpo.add_argument("--data", required=True, help="JSONL prompt dataset")
    p_grpo.add_argument(
        "--verifier",
        default="exact_json",
        help="Builtin verifier (exact_json, arithmetic) or module.path:callable",
    )
    p_grpo.add_argument("--group-size", type=int, default=4)
    p_grpo.add_argument("--max-completion-tokens", type=int, default=128)
    p_grpo.add_argument("--temperature", type=float, default=0.8)
    p_grpo.add_argument("--top-p", type=float, default=0.95)
    p_grpo.add_argument("--kl-beta", type=float, default=0.04)
    p_grpo.add_argument("--clip-eps", type=float, default=0.2)
    p_grpo.add_argument("--num-iterations", type=int, default=1)
    p_grpo.add_argument("--prompts-per-step", type=int, default=1)
    p_grpo.add_argument("--micro-batch-size", type=int, default=1)
    p_grpo.add_argument("--lr", type=float, default=2e-5)
    p_grpo.add_argument("--epochs", type=int, default=1)
    p_grpo.add_argument("--max-steps", type=int, default=None)
    p_grpo.set_defaults(func=_cmd_grpo)

    p_smoke = sub.add_parser(
        "smoke", help="Run offline end-to-end DPO + SimPO + GRPO smoke benchmark"
    )
    _add_common_model_args(p_smoke)
    p_smoke.add_argument("--dpo-steps", type=int, default=12)
    p_smoke.add_argument("--simpo-steps", type=int, default=10)
    p_smoke.add_argument("--grpo-prompts", type=int, default=8)
    p_smoke.add_argument("--grpo-group-size", type=int, default=4)
    p_smoke.add_argument("--grpo-max-tokens", type=int, default=48)
    p_smoke.set_defaults(func=_cmd_smoke)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
