# Copyright © 2026 midopa-dept

import errno
import hashlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.models import llama, plamo3
from mlx_lm.ossia import (
    CheckpointState,
    DPOConfig,
    LoRAConfig,
    PreferencePair,
    SimPOConfig,
    TokenizedSequence,
    apply_lora,
    compute_base_model_digest,
)
from mlx_lm.ossia import dpo as dpo_mod
from mlx_lm.ossia import load_checkpoint
from mlx_lm.ossia import logprobs as logprobs_mod
from mlx_lm.ossia import (
    peek_checkpoint,
    precompute_ref_logprobs,
    save_adapter,
    save_checkpoint,
    train_dpo,
    train_simpo,
)
from mlx_lm.ossia.cli import _validate_cli_checkpoint_and_paths, build_parser
from mlx_lm.tuner.utils import _is_lora_adapter


def _make_tiny_llama(seed: int = 0) -> llama.Model:
    mx.random.seed(seed)
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


def _make_pairs(count: int = 4) -> list[PreferencePair]:
    base = [
        PreferencePair(
            chosen=TokenizedSequence(tokens=[1, 4, 5, 10, 11, 12, 2], prompt_len=3),
            rejected=TokenizedSequence(
                tokens=[1, 4, 5, 25, 26, 27, 28, 2], prompt_len=3
            ),
        ),
        PreferencePair(
            chosen=TokenizedSequence(tokens=[1, 8, 9, 15, 16, 2], prompt_len=3),
            rejected=TokenizedSequence(tokens=[1, 8, 9, 31, 32, 33, 2], prompt_len=3),
        ),
        PreferencePair(
            chosen=TokenizedSequence(tokens=[1, 6, 7, 13, 14, 15, 2], prompt_len=3),
            rejected=TokenizedSequence(tokens=[1, 6, 7, 40, 41, 2], prompt_len=3),
        ),
        PreferencePair(
            chosen=TokenizedSequence(tokens=[1, 11, 12, 18, 19, 2], prompt_len=3),
            rejected=TokenizedSequence(tokens=[1, 11, 12, 42, 43, 44, 2], prompt_len=3),
        ),
        PreferencePair(
            chosen=TokenizedSequence(tokens=[1, 14, 15, 21, 22, 2], prompt_len=3),
            rejected=TokenizedSequence(tokens=[1, 14, 15, 45, 46, 2], prompt_len=3),
        ),
    ]
    return base[:count]


def _step_optimizer_once(model: llama.Model, opt: optim.Optimizer) -> None:
    grads = tree_unflatten(
        [
            (k, mx.full(v.shape, 0.01, dtype=v.dtype))
            for k, v in tree_flatten(model.trainable_parameters())
        ]
    )
    opt.update(model, grads)
    mx.eval(model.trainable_parameters(), opt.state)


class TestOssiaRefCacheAndCheckpoints(unittest.TestCase):
    def test_ref_logprob_cache_v3_identity_corruption_and_symlink_safety(self):
        model_a = _make_tiny_llama(seed=401)
        apply_lora(model_a, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        model_b = _make_tiny_llama(seed=999)
        apply_lora(model_b, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        pairs = _make_pairs(4)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cache_path = tmp_path / "ref_cache.json"

            # First run computes and writes v3 cache with payload_sha256.
            first = precompute_ref_logprobs(
                model_a, pairs, batch_size=2, cache_path=cache_path
            )
            self.assertTrue(cache_path.is_file())
            self.assertEqual(len(first), len(pairs))
            raw = json.loads(cache_path.read_text())
            self.assertEqual(raw["version"], 3)
            self.assertIn("payload_sha256", raw)

            # Second run hits cache with 0 forward passes.
            with patch.object(
                logprobs_mod,
                "sequence_logprobs",
                side_effect=AssertionError("should not run forward on cache hit"),
            ):
                cached = precompute_ref_logprobs(
                    model_a, pairs, batch_size=2, cache_path=cache_path
                )
            self.assertEqual(cached, first)

            # C1: Same-shape model with DIFFERENT base weights MUST mismatch!
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model_b, pairs, batch_size=2, cache_path=cache_path
                )

            # C1: Caller model_fingerprint is COMBINED (never overrides base digest!).
            fp_cache = tmp_path / "fp_cache.json"
            precompute_ref_logprobs(
                model_a,
                pairs,
                batch_size=2,
                cache_path=fp_cache,
                model_fingerprint="shared-tag",
            )
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model_b,
                    pairs,
                    batch_size=2,
                    cache_path=fp_cache,
                    model_fingerprint="shared-tag",
                )

            # C1: Base config-only change (rope_theta) invalidates cache.
            orig_rope = model_a.args.rope_theta
            model_a.args.rope_theta = orig_rope * 2.0
            try:
                with self.assertRaises(ValueError):
                    precompute_ref_logprobs(
                        model_a, pairs, batch_size=2, cache_path=cache_path
                    )
            finally:
                model_a.args.rope_theta = orig_rope

            # C1: disable_lora change and eval_mode change invalidate cache.
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model_a,
                    pairs,
                    batch_size=2,
                    disable_lora=False,
                    cache_path=cache_path,
                )
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model_a,
                    pairs,
                    batch_size=2,
                    eval_mode=False,
                    cache_path=cache_path,
                )

            # C1: LoRA scale-only change with disable_lora=False invalidates cache.
            sft_cache = tmp_path / "sft_cache.json"
            precompute_ref_logprobs(
                model_a,
                pairs,
                batch_size=2,
                disable_lora=False,
                cache_path=sft_cache,
            )
            for _, m in model_a.named_modules():
                if _is_lora_adapter(m):
                    m.scale = 4.0
                    break
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model_a,
                    pairs,
                    batch_size=2,
                    disable_lora=False,
                    cache_path=sft_cache,
                )

            # C1: Refuses deterministic caching when eval_mode=False & nonzero dropout.
            drop_model = _make_tiny_llama(seed=401)
            apply_lora(
                drop_model, LoRAConfig(rank=4, scale=2.0, dropout=0.1, num_layers=-1)
            )
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    drop_model,
                    pairs,
                    batch_size=2,
                    disable_lora=False,
                    eval_mode=False,
                    cache_path=tmp_path / "stochastic.json",
                )

            # C10: Corrupted/tampered caches rejected cleanly in strict mode and
            # recomputed cleanly when recompute_on_mismatch=True.
            valid_payload = json.loads(cache_path.read_text())
            bad_cases: list[tuple[str, str]] = [
                ("truncated", '{"version": 2, "cache_hash":'),
                ("non_object", "[1, 2, 3]"),
                (
                    "tampered_score",
                    json.dumps(
                        {
                            **valid_payload,
                            "ref_logprobs": [
                                [valid_payload["ref_logprobs"][0][0] + 1.0, 0.0],
                                *valid_payload["ref_logprobs"][1:],
                            ],
                        }
                    ),
                ),
                (
                    "bool_score",
                    json.dumps(
                        {
                            **valid_payload,
                            "ref_logprobs": [
                                [True, -1.0],
                                *valid_payload["ref_logprobs"][1:],
                            ],
                        }
                    ),
                ),
                (
                    "string_score",
                    json.dumps(
                        {
                            **valid_payload,
                            "ref_logprobs": [
                                ["-1.0", -1.0],
                                *valid_payload["ref_logprobs"][1:],
                            ],
                        }
                    ),
                ),
                (
                    "nan_score",
                    json.dumps(
                        {
                            **valid_payload,
                            "ref_logprobs": [
                                [float("nan"), -1.0],
                                *valid_payload["ref_logprobs"][1:],
                            ],
                        }
                    ),
                ),
            ]
            for label, body in bad_cases:
                with self.subTest(bad_case=label):
                    bad_path = tmp_path / f"bad_{label}.json"
                    bad_path.write_text(body, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        precompute_ref_logprobs(
                            model_a, pairs, batch_size=2, cache_path=bad_path
                        )
                    recomputed = precompute_ref_logprobs(
                        model_a,
                        pairs,
                        batch_size=2,
                        cache_path=bad_path,
                        recompute_on_mismatch=True,
                    )
                    self.assertEqual(recomputed, first)

            # C10: Pre-existing symlink at cache_path is replaced without touching target!
            sentinel = tmp_path / "sentinel.txt"
            sentinel.write_text("DO_NOT_MODIFY", encoding="utf-8")
            symlink_cache = tmp_path / "link_cache.json"
            try:
                os.symlink(sentinel, symlink_cache)
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.EACCES, errno.ENOTSUP):
                    raise
            else:
                out_via_link = precompute_ref_logprobs(
                    model_a,
                    pairs,
                    batch_size=2,
                    cache_path=symlink_cache,
                    recompute_on_mismatch=True,
                )
                self.assertEqual(out_via_link, first)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "DO_NOT_MODIFY")
                self.assertFalse(symlink_cache.is_symlink())

            # C10: Concurrent cache writers use unique temp files without colliding.
            conc_cache = tmp_path / "concurrent_cache.json"
            expected_hash = json.loads(cache_path.read_text())["cache_hash"]

            def _write_once(_: int) -> None:
                logprobs_mod.save_ref_logprobs_cache(
                    conc_cache, first, cache_hash=expected_hash
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(_write_once, range(8)))
            loaded_conc = logprobs_mod.load_ref_logprobs_cache(
                conc_cache, expected_hash=expected_hash, expected_count=len(pairs)
            )
            self.assertEqual(loaded_conc, first)

            # C10: Invalid UTF-8 and 400-digit OverflowError integer scores handled cleanly
            # in both strict mode and refresh (recompute_on_mismatch=True) mode.
            utf8_cache = tmp_path / "bad_utf8.json"
            utf8_cache.write_bytes(b"\xff\xfe\xfd")
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model_a, pairs, batch_size=2, cache_path=utf8_cache
                )
            self.assertEqual(
                precompute_ref_logprobs(
                    model_a,
                    pairs,
                    batch_size=2,
                    cache_path=utf8_cache,
                    recompute_on_mismatch=True,
                ),
                first,
            )

            huge_int_cache = tmp_path / "huge_int.json"
            huge_payload = dict(valid_payload)
            huge_payload["ref_logprobs"] = [
                [10**400, -1.0],
                *valid_payload["ref_logprobs"][1:],
            ]
            huge_int_cache.write_text(json.dumps(huge_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model_a, pairs, batch_size=2, cache_path=huge_int_cache
                )
            self.assertEqual(
                precompute_ref_logprobs(
                    model_a,
                    pairs,
                    batch_size=2,
                    cache_path=huge_int_cache,
                    recompute_on_mismatch=True,
                ),
                first,
            )

            # R2-1 (C1): PLaMo3 stores config on `.config` (not `.args`); toggling
            # `scale_embedding` with identical weight tensors MUST change base digest
            # and invalidate both ref-logprob cache and SimPO checkpoint resume!
            def _make_tiny_plamo3(scale_embedding: bool) -> plamo3.Model:
                mx.random.seed(415)
                cfg = plamo3.ModelArgs(
                    hidden_size=32,
                    num_hidden_layers=1,
                    intermediate_size=64,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    vocab_size=64,
                    scale_embedding=scale_embedding,
                )
                m = plamo3.Model(cfg)
                mx.eval(m.parameters())
                return m

            p_false = _make_tiny_plamo3(scale_embedding=False)
            p_true = _make_tiny_plamo3(scale_embedding=True)
            self.assertNotEqual(
                compute_base_model_digest(p_false),
                compute_base_model_digest(p_true),
            )
            plamo_cache = tmp_path / "plamo3_ref.json"
            precompute_ref_logprobs(
                p_false, pairs[:2], batch_size=2, cache_path=plamo_cache
            )
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    p_true, pairs[:2], batch_size=2, cache_path=plamo_cache
                )

            # SimPO checkpoint resume also rejects PLaMo3 scale_embedding toggle!
            plamo_ckpt = tmp_path / "plamo3_simpo_ckpt"
            plamo_lora = LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1)
            mx.random.seed(417)
            apply_lora(p_false, plamo_lora)
            train_simpo(
                p_false,
                pairs[:2],
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=1e-3,
                    batch_size=1,
                    epochs=2,
                    max_steps=1,
                    seed=5,
                    checkpoint_dir=plamo_ckpt,
                ),
                lora_config=plamo_lora,
            )
            mx.random.seed(417)
            apply_lora(p_true, plamo_lora)
            with self.assertRaises(ValueError):
                train_simpo(
                    p_true,
                    pairs[:2],
                    SimPOConfig(
                        beta=2.0,
                        gamma=1.0,
                        learning_rate=1e-3,
                        batch_size=1,
                        epochs=2,
                        seed=5,
                        resume_from=plamo_ckpt,
                    ),
                    lora_config=plamo_lora,
                )

            # R2-1 (C1): Standalone nn.Dropout (non-LoRA) refuses deterministic caching
            # in eval_mode=False even when disable_lora=True!
            class ModelWithStandaloneDropout(nn.Module):
                def __init__(self, inner: llama.Model):
                    super().__init__()
                    self.inner = inner
                    self.drop = nn.Dropout(0.2)

                def __call__(self, inputs: mx.array) -> mx.array:
                    return self.drop(self.inner(inputs))

            stoch_wrapper = ModelWithStandaloneDropout(_make_tiny_llama(seed=416))
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    stoch_wrapper,
                    pairs[:2],
                    batch_size=2,
                    disable_lora=True,
                    eval_mode=False,
                    cache_path=tmp_path / "standalone_drop.json",
                )

    def test_immutable_generation_checkpoints_failure_injection_and_premutation_guards(
        self,
    ):
        lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)
        model = _make_tiny_llama(seed=410)
        mx.random.seed(411)
        apply_lora(model, lora_cfg)
        opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.01, bias_correction=True)
        _step_optimizer_once(model, opt)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            ckpt_dir = tmp_path / "ckpt"

            # Save generation 1 cleanly.
            st1 = CheckpointState(algorithm="dpo", step=1, epoch=0, sample_index=1)
            gen1_dir = save_checkpoint(ckpt_dir, model, opt, st1, lora_config=lora_cfg)
            self.assertTrue((ckpt_dir / "LATEST").is_file())
            self.assertTrue((gen1_dir / "adapters.safetensors").is_file())
            self.assertTrue((gen1_dir / "optimizer.safetensors").is_file())
            self.assertTrue((gen1_dir / "state.json").is_file())
            self.assertTrue((gen1_dir / "adapter_config.json").is_file())
            gen1_name = st1.generation
            step1_adapters = {
                k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())
            }
            step1_opt = {k: mx.array(v) for k, v in tree_flatten(opt.state)}
            mx.eval(step1_adapters, step1_opt)

            # Advance to step 2 and inject crash during optimizer.safetensors write!
            _step_optimizer_once(model, opt)
            orig_save = mx.save_safetensors
            call_count = {"n": 0}

            def _fail_on_second_save(path_str, tensors):
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise OSError("simulated power loss during optimizer save")
                return orig_save(path_str, tensors)

            with patch.object(mx, "save_safetensors", side_effect=_fail_on_second_save):
                with self.assertRaises(OSError):
                    save_checkpoint(
                        ckpt_dir,
                        model,
                        opt,
                        CheckpointState(
                            algorithm="dpo", step=2, epoch=0, sample_index=2
                        ),
                        lora_config=lora_cfg,
                    )

            # LATEST MUST still point to generation 1, and generation 1 loads cleanly!
            peeked = peek_checkpoint(ckpt_dir)
            self.assertEqual(peeked.generation, gen1_name)
            self.assertEqual(peeked.step, 1)

            fresh = _make_tiny_llama(seed=410)
            mx.random.seed(999)
            apply_lora(fresh, lora_cfg)
            fresh_opt = optim.AdamW(
                learning_rate=1e-3, weight_decay=0.01, bias_correction=True
            )
            loaded_st = load_checkpoint(ckpt_dir, fresh, fresh_opt)
            self.assertEqual(loaded_st.step, 1)
            for k, v in tree_flatten(fresh.trainable_parameters()):
                self.assertTrue(mx.array_equal(v, step1_adapters[k]))
            for k, v in tree_flatten(fresh_opt.state):
                self.assertTrue(mx.array_equal(v, step1_opt[k]))

            # Reject incomplete post-update snapshot (step > 0, uninitialized optimizer).
            latest_before_rejects = (ckpt_dir / "LATEST").read_text(encoding="utf-8")
            uninit_opt = optim.AdamW(learning_rate=1e-3, bias_correction=True)
            with self.assertRaises(ValueError):
                save_checkpoint(
                    ckpt_dir,
                    fresh,
                    uninit_opt,
                    CheckpointState(algorithm="dpo", step=1, epoch=0, sample_index=1),
                )
            self.assertEqual(
                (ckpt_dir / "LATEST").read_text(encoding="utf-8"),
                latest_before_rejects,
            )

            # R2-3 (C2): Reject step-0 save when optimizer is already at step 1!
            with self.assertRaises(ValueError):
                save_checkpoint(
                    ckpt_dir,
                    fresh,
                    fresh_opt,
                    CheckpointState(algorithm="dpo", step=0, epoch=0, sample_index=0),
                )
            self.assertEqual(
                (ckpt_dir / "LATEST").read_text(encoding="utf-8"),
                latest_before_rejects,
            )

            # R2-3 (C2): Reject wrong-shaped or wrong-dtype Adam moments BEFORE publishing!
            valid_opt_flat = dict(tree_flatten(fresh_opt.state))
            first_m_key = next(k for k in valid_opt_flat if k.endswith(".m"))
            orig_m = valid_opt_flat[first_m_key]

            wrong_shape_flat = dict(valid_opt_flat)
            wrong_shape_flat[first_m_key] = mx.zeros((1, 1), dtype=orig_m.dtype)
            fresh_opt.state = tree_unflatten(list(wrong_shape_flat.items()))
            fresh_opt._initialized = True
            with self.assertRaises(ValueError):
                save_checkpoint(
                    ckpt_dir,
                    fresh,
                    fresh_opt,
                    CheckpointState(algorithm="dpo", step=1, epoch=0, sample_index=1),
                )
            self.assertEqual(
                (ckpt_dir / "LATEST").read_text(encoding="utf-8"),
                latest_before_rejects,
            )

            wrong_dtype_flat = dict(valid_opt_flat)
            wrong_dtype_flat[first_m_key] = mx.zeros(orig_m.shape, dtype=mx.float16)
            fresh_opt.state = tree_unflatten(list(wrong_dtype_flat.items()))
            fresh_opt._initialized = True
            with self.assertRaises(ValueError):
                save_checkpoint(
                    ckpt_dir,
                    fresh,
                    fresh_opt,
                    CheckpointState(algorithm="dpo", step=1, epoch=0, sample_index=1),
                )
            self.assertEqual(
                (ckpt_dir / "LATEST").read_text(encoding="utf-8"),
                latest_before_rejects,
            )

            # R3 (C2): Optimizer with float32 step=1.0 MUST be rejected (expected uint64)
            # and MUST leave prior LATEST pointer unchanged!
            bad_step_dtype_flat = dict(valid_opt_flat)
            bad_step_dtype_flat["step"] = mx.array(1.0, dtype=mx.float32)
            fresh_opt.state = tree_unflatten(list(bad_step_dtype_flat.items()))
            fresh_opt._initialized = True
            with self.assertRaises(ValueError):
                save_checkpoint(
                    ckpt_dir,
                    fresh,
                    fresh_opt,
                    CheckpointState(algorithm="dpo", step=1, epoch=0, sample_index=1),
                )
            self.assertEqual(
                (ckpt_dir / "LATEST").read_text(encoding="utf-8"),
                latest_before_rejects,
            )

            # Reject non-finite optimizer tensor BEFORE writing anything new.
            bad_opt_state = dict(valid_opt_flat)
            bad_opt_state[first_m_key] = mx.full(
                orig_m.shape,
                float("nan"),
                dtype=orig_m.dtype,
            )
            fresh_opt.state = tree_unflatten(list(bad_opt_state.items()))
            fresh_opt._initialized = True
            with self.assertRaises(ValueError):
                save_checkpoint(
                    ckpt_dir,
                    fresh,
                    fresh_opt,
                    CheckpointState(algorithm="dpo", step=1, epoch=0, sample_index=1),
                )
            self.assertEqual(
                (ckpt_dir / "LATEST").read_text(encoding="utf-8"),
                latest_before_rejects,
            )
            self.assertEqual(peek_checkpoint(ckpt_dir).generation, gen1_name)

            # R2-3 (C2): Loading a step-0 snapshot (no moments) resets an already-used
            # optimizer so stale moments never survive!
            step0_root = tmp_path / "step0_ckpt"
            s0_model = _make_tiny_llama(seed=410)
            apply_lora(s0_model, lora_cfg)
            s0_opt = optim.AdamW(learning_rate=1e-3, bias_correction=True)
            save_checkpoint(
                step0_root,
                s0_model,
                s0_opt,
                CheckpointState(algorithm="dpo", step=0, epoch=0, sample_index=0),
                lora_config=lora_cfg,
            )
            used_opt = optim.AdamW(learning_rate=1e-3, bias_correction=True)
            _step_optimizer_once(s0_model, used_opt)
            self.assertEqual(int(used_opt.state["step"].item()), 1)
            load_checkpoint(step0_root, s0_model, used_opt)
            self.assertEqual(int(used_opt.state["step"].item()), 0)
            self.assertFalse(getattr(used_opt, "_initialized", False))
            self.assertFalse(
                any(
                    k.endswith(".m") or k.endswith(".v")
                    for k, _ in tree_flatten(used_opt.state)
                )
            )

            # Pre-mutation atomicity on load_checkpoint: corrupt optimizer.safetensors
            # (missing key, with recomputed file digest so tensor schema check fires)
            # and verify live model & optimizer remain 100% UNCHANGED!
            corrupt_root = tmp_path / "corrupt_ckpt"
            save_checkpoint(
                corrupt_root,
                model,
                opt,
                CheckpointState(algorithm="dpo", step=2, epoch=0, sample_index=2),
                lora_config=lora_cfg,
            )
            corrupt_gen = corrupt_root / peek_checkpoint(corrupt_root).generation
            corrupt_opt_path = corrupt_gen / "optimizer.safetensors"
            opt_loaded = dict(mx.load(str(corrupt_opt_path)))
            dropped_key = next(k for k in opt_loaded if k.endswith(".v"))
            del opt_loaded[dropped_key]
            mx.save_safetensors(str(corrupt_opt_path), opt_loaded)

            # First test SHA-256 rejection without updating manifest.
            victim = _make_tiny_llama(seed=410)
            mx.random.seed(777)
            apply_lora(victim, lora_cfg)
            victim_opt = optim.AdamW(
                learning_rate=1e-3, weight_decay=0.01, bias_correction=True
            )
            _step_optimizer_once(victim, victim_opt)
            before_adapters = {
                k: mx.array(v) for k, v in tree_flatten(victim.trainable_parameters())
            }
            before_opt = {k: mx.array(v) for k, v in tree_flatten(victim_opt.state)}
            mx.eval(before_adapters, before_opt)

            with self.assertRaises(ValueError):
                load_checkpoint(corrupt_root, victim, victim_opt)
            for k, v in tree_flatten(victim.trainable_parameters()):
                self.assertTrue(mx.array_equal(v, before_adapters[k]))
            for k, v in tree_flatten(victim_opt.state):
                self.assertTrue(mx.array_equal(v, before_opt[k]))

            # Now also update manifest SHA-256 so tensor key validation fires directly!
            st_path = corrupt_gen / "state.json"
            st_raw = json.loads(st_path.read_text())
            st_raw["files"]["optimizer.safetensors"] = {
                "sha256": hashlib.sha256(corrupt_opt_path.read_bytes()).hexdigest(),
                "bytes": corrupt_opt_path.stat().st_size,
            }
            st_path.write_text(json.dumps(st_raw, indent=2, sort_keys=True) + "\n")
            latest_p = corrupt_root / "LATEST"
            latest_raw = json.loads(latest_p.read_text())
            latest_raw["state_sha256"] = hashlib.sha256(
                st_path.read_bytes()
            ).hexdigest()
            latest_p.write_text(json.dumps(latest_raw, indent=2, sort_keys=True) + "\n")

            with self.assertRaises(ValueError):
                load_checkpoint(corrupt_root, victim, victim_opt)
            for k, v in tree_flatten(victim.trainable_parameters()):
                self.assertTrue(mx.array_equal(v, before_adapters[k]))
            for k, v in tree_flatten(victim_opt.state):
                self.assertTrue(mx.array_equal(v, before_opt[k]))

            # Path traversal and mismatched LATEST.step are rejected immediately.
            bad_latest = tmp_path / "trav_ckpt"
            bad_latest.mkdir()
            (bad_latest / "LATEST").write_text(
                json.dumps(
                    {
                        "version": 2,
                        "step": 1,
                        "generation": "../corrupt_ckpt",
                        "state_sha256": "0" * 64,
                    }
                )
            )
            with self.assertRaises(ValueError):
                peek_checkpoint(bad_latest)

            # Mismatched LATEST.step vs state.json step is rejected immediately.
            bad_step_root = tmp_path / "bad_step_ptr"
            save_checkpoint(
                bad_step_root,
                model,
                opt,
                CheckpointState(algorithm="dpo", step=2, epoch=0, sample_index=2),
                lora_config=lora_cfg,
            )
            bs_latest = bad_step_root / "LATEST"
            bs_raw = json.loads(bs_latest.read_text(encoding="utf-8"))
            bs_raw["step"] = 999
            bs_latest.write_text(json.dumps(bs_raw, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                peek_checkpoint(bad_step_root)

            # R2-2 (C2): CLI path overlap rejection covers --checkpoint-dir,
            # --resume-from (including LATEST generation subdir and aliased export
            # files), and --ref-cache; original root remains intact and loadable!
            parser = build_parser()
            same_dir_args = parser.parse_args(
                [
                    "dpo",
                    "--model",
                    "org/m",
                    "--data",
                    "d.jsonl",
                    "--output",
                    str(tmp_path / "shared"),
                    "--checkpoint-dir",
                    str(tmp_path / "shared"),
                ]
            )
            with self.assertRaises(ValueError):
                _validate_cli_checkpoint_and_paths(same_dir_args)

            nested_ref_args = parser.parse_args(
                [
                    "dpo",
                    "--model",
                    "org/m",
                    "--data",
                    "d.jsonl",
                    "--output",
                    str(tmp_path / "out"),
                    "--checkpoint-dir",
                    str(tmp_path / "ckpt_cli"),
                    "--ref-cache",
                    str(tmp_path / "ckpt_cli" / "refs.json"),
                ]
            )
            with self.assertRaises(ValueError):
                _validate_cli_checkpoint_and_paths(nested_ref_args)

            resume_gen_overlap = parser.parse_args(
                [
                    "dpo",
                    "--model",
                    "org/m",
                    "--data",
                    "d.jsonl",
                    "--resume-from",
                    str(ckpt_dir),
                    "--output",
                    str(ckpt_dir / gen1_name),
                ]
            )
            with self.assertRaises(ValueError):
                _validate_cli_checkpoint_and_paths(resume_gen_overlap)

            # Aliased symlinked export file pointing into resume generation rejected too!
            alias_out = tmp_path / "alias_out"
            alias_out.mkdir()
            try:
                os.symlink(
                    ckpt_dir / gen1_name / "adapters.safetensors",
                    alias_out / "adapters.safetensors",
                )
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.EACCES, errno.ENOTSUP):
                    raise
            else:
                alias_overlap = parser.parse_args(
                    [
                        "dpo",
                        "--model",
                        "org/m",
                        "--data",
                        "d.jsonl",
                        "--resume-from",
                        str(ckpt_dir),
                        "--output",
                        str(alias_out),
                    ]
                )
                with self.assertRaises(ValueError):
                    _validate_cli_checkpoint_and_paths(alias_overlap)

            # R3 (C2): Hard-linked adapter_config.json rejected by CLI validator, AND
            # direct save_adapter atomic replacement never mutates the source inode!
            hardlink_out = tmp_path / "hardlink_out"
            hardlink_out.mkdir()
            src_cfg_path = ckpt_dir / gen1_name / "adapter_config.json"
            src_cfg_before = src_cfg_path.read_bytes()
            try:
                os.link(src_cfg_path, hardlink_out / "adapter_config.json")
            except OSError as exc:
                if exc.errno not in (
                    errno.EPERM,
                    errno.EACCES,
                    errno.ENOTSUP,
                    errno.EXDEV,
                ):
                    raise
            else:
                hardlink_overlap = parser.parse_args(
                    [
                        "dpo",
                        "--model",
                        "org/m",
                        "--data",
                        "d.jsonl",
                        "--resume-from",
                        str(ckpt_dir),
                        "--output",
                        str(hardlink_out),
                    ]
                )
                with self.assertRaises(ValueError):
                    _validate_cli_checkpoint_and_paths(hardlink_overlap)

                # Direct save_adapter replaces hard link with a fresh inode without
                # modifying the source checkpoint's adapter_config.json!
                save_adapter(
                    fresh,
                    hardlink_out,
                    lora_cfg,
                    extra_config={"trainer": "dpo", "model_path": "org/m"},
                )
                self.assertEqual(src_cfg_path.read_bytes(), src_cfg_before)
                self.assertFalse(
                    os.path.samefile(src_cfg_path, hardlink_out / "adapter_config.json")
                )

            # Original checkpoint root ckpt_dir remains completely intact and loadable!
            verify_m = _make_tiny_llama(seed=410)
            apply_lora(verify_m, lora_cfg)
            verify_opt = optim.AdamW(
                learning_rate=1e-3, weight_decay=0.01, bias_correction=True
            )
            self.assertEqual(load_checkpoint(ckpt_dir, verify_m, verify_opt).step, 1)

    def test_dpo_mid_epoch_and_cross_epoch_resume_exact_parity_with_optimizer_and_dropout(
        self,
    ):
        # C3 / R2-4: 5 pairs, batch_size=1, grad_accum_steps=2, epochs=2 => 6 total updates
        # (3 per epoch, flushing the partial 1-pair final window at every epoch boundary!).
        pairs = _make_pairs(5)
        lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)

        def _make_dpo_model(dropout: float = 0.0) -> llama.Model:
            m = _make_tiny_llama(seed=402)
            mx.random.seed(403)
            apply_lora(m, LoRAConfig(rank=4, scale=2.0, dropout=dropout, num_layers=-1))
            return m

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            base_ckpt = tmp_path / "base_ckpt"
            res_ckpt = tmp_path / "res_ckpt"
            ref_cache = tmp_path / "refs.json"

            # Uninterrupted baseline (also saved at completion so we compare optimizer tensors!).
            baseline_model = _make_dpo_model()
            baseline_res = train_dpo(
                baseline_model,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    split_backward=True,
                    seed=19,
                    rpo_alpha=0.25,
                    checkpoint_dir=base_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(baseline_res.steps), 6)
            self.assertEqual(baseline_res.exit_reason, "completed")
            base_gen = base_ckpt / baseline_res.saved_generation
            base_opt_tensors = mx.load(str(base_gen / "optimizer.safetensors"))

            # Phase 1: stop mid-epoch-0 at step 1 (after pairs 0,1; next cursor = epoch 0, sample 2).
            part1_model = _make_dpo_model()
            part1_res = train_dpo(
                part1_model,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    max_steps=1,
                    split_backward=True,
                    seed=19,
                    rpo_alpha=0.25,
                    ref_cache_path=ref_cache,
                    checkpoint_dir=res_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(part1_res.steps), 1)
            self.assertEqual(part1_res.exit_reason, "max_steps")
            p1_state = peek_checkpoint(res_ckpt)
            self.assertEqual(
                (p1_state.step, p1_state.epoch, p1_state.sample_index), (1, 0, 2)
            )
            self.assertFalse(p1_state.done)

            # Strict resume guards reject reordered dataset, changed grad_accum,
            # changed learning_rate, different base weights, and different LoRA scale.
            for label, bad_model, bad_pairs, bad_cfg in [
                (
                    "reordered_dataset",
                    _make_dpo_model(),
                    list(reversed(pairs)),
                    DPOConfig(
                        beta=0.2,
                        learning_rate=5e-3,
                        batch_size=1,
                        grad_accum_steps=2,
                        epochs=2,
                        split_backward=True,
                        seed=19,
                        rpo_alpha=0.25,
                        resume_from=res_ckpt,
                    ),
                ),
                (
                    "changed_grad_accum",
                    _make_dpo_model(),
                    pairs,
                    DPOConfig(
                        beta=0.2,
                        learning_rate=5e-3,
                        batch_size=1,
                        grad_accum_steps=1,
                        epochs=2,
                        split_backward=True,
                        seed=19,
                        rpo_alpha=0.25,
                        ref_cache_path=ref_cache,
                        resume_from=res_ckpt,
                    ),
                ),
                (
                    "changed_lr",
                    _make_dpo_model(),
                    pairs,
                    DPOConfig(
                        beta=0.2,
                        learning_rate=1e-4,
                        batch_size=1,
                        grad_accum_steps=2,
                        epochs=2,
                        split_backward=True,
                        seed=19,
                        rpo_alpha=0.25,
                        ref_cache_path=ref_cache,
                        resume_from=res_ckpt,
                    ),
                ),
                (
                    "different_base",
                    _make_tiny_llama(seed=999),
                    pairs,
                    DPOConfig(
                        beta=0.2,
                        learning_rate=5e-3,
                        batch_size=1,
                        grad_accum_steps=2,
                        epochs=2,
                        split_backward=True,
                        seed=19,
                        rpo_alpha=0.25,
                        resume_from=res_ckpt,
                    ),
                ),
            ]:
                with self.subTest(mismatch=label):
                    if label == "different_base":
                        apply_lora(bad_model, lora_cfg)
                    with self.assertRaises(ValueError):
                        train_dpo(bad_model, bad_pairs, bad_cfg, lora_config=lora_cfg)

            # Phase 2: resume cleanly through epoch 0 remainder and full epoch 1!
            part2_model = _make_dpo_model()
            part2_res = train_dpo(
                part2_model,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    split_backward=True,
                    seed=19,
                    rpo_alpha=0.25,
                    ref_cache_path=ref_cache,
                    checkpoint_dir=res_ckpt,
                    resume_from=res_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(part2_res.resumed_from_step, 1)
            self.assertEqual([s.step for s in part2_res.steps], [2, 3, 4, 5, 6])
            self.assertEqual(part2_res.exit_reason, "completed")

            for s_base, s_res in zip(baseline_res.steps[1:], part2_res.steps):
                self.assertAlmostEqual(s_base.loss, s_res.loss, delta=1e-5)
                self.assertAlmostEqual(s_base.margin, s_res.margin, delta=1e-5)
                self.assertAlmostEqual(
                    s_base.chosen_delta, s_res.chosen_delta, delta=1e-5
                )

            # Compare ALL final adapter tensors AND ALL final optimizer tensors!
            for (k1, v1), (k2, v2) in zip(
                tree_flatten(baseline_model.trainable_parameters()),
                tree_flatten(part2_model.trainable_parameters()),
            ):
                self.assertEqual(k1, k2)
                self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-5, k1)

            res_gen = res_ckpt / part2_res.saved_generation
            res_opt_tensors = mx.load(str(res_gen / "optimizer.safetensors"))
            self.assertEqual(set(base_opt_tensors.keys()), set(res_opt_tensors.keys()))
            for k in sorted(base_opt_tensors):
                diff = float(
                    mx.max(
                        mx.abs(
                            base_opt_tensors[k].astype(mx.float32)
                            - res_opt_tensors[k].astype(mx.float32)
                        )
                    ).item()
                )
                self.assertLess(diff, 1e-5, f"optimizer tensor mismatch on {k}")

            # C3: Nonzero dropout in joint mode matches uninterrupted run via MLX RNG restore!
            drop_base_ckpt = tmp_path / "drop_base"
            drop_res_ckpt = tmp_path / "drop_res"
            drop_lora = LoRAConfig(rank=4, scale=2.0, dropout=0.2, num_layers=-1)

            dm_base = _make_dpo_model(dropout=0.2)
            dm_base_res = train_dpo(
                dm_base,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=1,
                    split_backward=False,
                    seed=31,
                    checkpoint_dir=drop_base_ckpt,
                ),
                lora_config=drop_lora,
            )
            self.assertEqual(len(dm_base_res.steps), 3)

            dm_p1 = _make_dpo_model(dropout=0.2)
            train_dpo(
                dm_p1,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=1,
                    max_steps=1,
                    split_backward=False,
                    seed=31,
                    checkpoint_dir=drop_res_ckpt,
                ),
                lora_config=drop_lora,
            )
            dm_p2 = _make_dpo_model(dropout=0.2)
            dm_p2_res = train_dpo(
                dm_p2,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=1,
                    split_backward=False,
                    seed=31,
                    checkpoint_dir=drop_res_ckpt,
                    resume_from=drop_res_ckpt,
                ),
                lora_config=drop_lora,
            )
            self.assertEqual([s.step for s in dm_p2_res.steps], [2, 3])
            for (k1, v1), (k2, v2) in zip(
                tree_flatten(dm_base.trainable_parameters()),
                tree_flatten(dm_p2.trainable_parameters()),
            ):
                self.assertEqual(k1, k2)
                self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-5, k1)

            # R2-4 (C3/C11): Unaligned epoch-budget extension (5 pairs, batch 1,
            # grad_accum=2: 1 epoch -> extend to 2 epochs == continuous 2 epochs)
            # verified for BOTH DPO and SimPO on adapters AND optimizer tensors!
            ext_dpo_ckpt = tmp_path / "ext_dpo_ckpt"
            ext_m1 = _make_dpo_model()
            r1 = train_dpo(
                ext_m1,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=1,
                    split_backward=True,
                    seed=19,
                    rpo_alpha=0.25,
                    ref_cache_path=ref_cache,
                    checkpoint_dir=ext_dpo_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(r1.steps), 3)
            self.assertTrue(peek_checkpoint(ext_dpo_ckpt).done)

            ext_m2 = _make_dpo_model()
            r2 = train_dpo(
                ext_m2,
                pairs,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    split_backward=True,
                    seed=19,
                    rpo_alpha=0.25,
                    ref_cache_path=ref_cache,
                    checkpoint_dir=ext_dpo_ckpt,
                    resume_from=ext_dpo_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual([s.step for s in r2.steps], [4, 5, 6])
            self.assertEqual(r2.resumed_generation, r1.saved_generation)
            self.assertNotEqual(r2.saved_generation, r1.saved_generation)
            for (k1, v1), (k2, v2) in zip(
                tree_flatten(baseline_model.trainable_parameters()),
                tree_flatten(ext_m2.trainable_parameters()),
            ):
                self.assertEqual(k1, k2)
                self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-5, k1)
            ext_dpo_opt = mx.load(
                str(ext_dpo_ckpt / r2.saved_generation / "optimizer.safetensors")
            )
            for k in sorted(base_opt_tensors):
                diff = float(
                    mx.max(
                        mx.abs(
                            base_opt_tensors[k].astype(mx.float32)
                            - ext_dpo_opt[k].astype(mx.float32)
                        )
                    ).item()
                )
                self.assertLess(diff, 1e-5, f"DPO extended optimizer mismatch on {k}")

            # Same unaligned 5-pair 1+1 epoch extension parity check for SimPO!
            simpo_base_ckpt = tmp_path / "simpo_ext_base"
            simpo_ext_ckpt = tmp_path / "simpo_ext_res"
            sb_model = _make_dpo_model()
            sb_res = train_simpo(
                sb_model,
                pairs,
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    split_backward=True,
                    seed=23,
                    checkpoint_dir=simpo_base_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(sb_res.steps), 6)
            sb_opt = mx.load(
                str(simpo_base_ckpt / sb_res.saved_generation / "optimizer.safetensors")
            )

            se1_model = _make_dpo_model()
            se1_res = train_simpo(
                se1_model,
                pairs,
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=1,
                    split_backward=True,
                    seed=23,
                    checkpoint_dir=simpo_ext_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(se1_res.steps), 3)
            self.assertTrue(peek_checkpoint(simpo_ext_ckpt).done)

            se2_model = _make_dpo_model()
            se2_res = train_simpo(
                se2_model,
                pairs,
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    split_backward=True,
                    seed=23,
                    checkpoint_dir=simpo_ext_ckpt,
                    resume_from=simpo_ext_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual([s.step for s in se2_res.steps], [4, 5, 6])
            for (k1, v1), (k2, v2) in zip(
                tree_flatten(sb_model.trainable_parameters()),
                tree_flatten(se2_model.trainable_parameters()),
            ):
                self.assertEqual(k1, k2)
                self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-5, k1)
            se2_opt = mx.load(
                str(simpo_ext_ckpt / se2_res.saved_generation / "optimizer.safetensors")
            )
            for k in sorted(sb_opt):
                diff = float(
                    mx.max(
                        mx.abs(
                            sb_opt[k].astype(mx.float32) - se2_opt[k].astype(mx.float32)
                        )
                    ).item()
                )
                self.assertLess(diff, 1e-5, f"SimPO extended optimizer mismatch on {k}")

            # C3: SFT-reference run (disable_lora_for_ref=False) rejects mismatched SFT ref on resume!
            sft_ckpt = tmp_path / "sft_ckpt"
            sft_m1 = _make_dpo_model()
            for _, mod in sft_m1.named_modules():
                if _is_lora_adapter(mod):
                    mod.lora_b = mx.full(mod.lora_b.shape, 0.2, dtype=mod.lora_b.dtype)
            mx.eval(sft_m1.trainable_parameters())
            train_dpo(
                sft_m1,
                _make_pairs(4),
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-3,
                    batch_size=2,
                    epochs=2,
                    max_steps=1,
                    seed=17,
                    checkpoint_dir=sft_ckpt,
                ),
                disable_lora_for_ref=False,
                lora_config=lora_cfg,
            )
            # Resuming onto fresh zero-init LoRA without original SFT ref cache fails ref_digest check!
            wrong_sft = _make_dpo_model()
            with self.assertRaises(ValueError):
                train_dpo(
                    wrong_sft,
                    _make_pairs(4),
                    DPOConfig(
                        beta=0.2,
                        learning_rate=5e-3,
                        batch_size=2,
                        epochs=2,
                        seed=17,
                        resume_from=sft_ckpt,
                    ),
                    disable_lora_for_ref=False,
                    lora_config=lora_cfg,
                )

    def test_deadlines_validation_already_completed_and_simultaneous_limits(self):
        pairs = _make_pairs(4)
        lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)
        model = _make_tiny_llama(seed=405)
        apply_lora(model, lora_cfg)

        # C6: Missing checkpoint_dir with max_hours or save_every_steps raises immediately.
        with self.assertRaises(ValueError):
            train_dpo(model, pairs, DPOConfig(max_hours=1.0))
        with self.assertRaises(ValueError):
            train_dpo(model, pairs, DPOConfig(save_every_steps=5))
        with self.assertRaises(ValueError):
            train_simpo(model, pairs, SimPOConfig(max_hours=0.5))
        with self.assertRaises(ValueError):
            train_simpo(
                model, pairs, SimPOConfig(max_hours=float("nan"), checkpoint_dir="x")
            )
        with self.assertRaises(ValueError):
            train_simpo(model, pairs, SimPOConfig(max_hours=-0.1, checkpoint_dir="x"))
        with self.assertRaises(ValueError):
            train_simpo(
                model, pairs, SimPOConfig(save_every_steps=-1, checkpoint_dir="x")
            )
        with self.assertRaises(ValueError):
            train_simpo(model, pairs, SimPOConfig(epochs=0))
        with self.assertRaises(ValueError):
            train_simpo(model, pairs, SimPOConfig(max_steps=0))

        # CLI validator also fails fast before model load.
        parser = build_parser()
        no_ckpt_args = parser.parse_args(
            [
                "dpo",
                "--model",
                "org/m",
                "--data",
                "d.jsonl",
                "--output",
                "out",
                "--max-hours",
                "1.0",
            ]
        )
        with self.assertRaises(ValueError):
            _validate_cli_checkpoint_and_paths(no_ckpt_args)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            ckpt_dir = tmp_path / "simpo_ckpt"

            # max_hours=0.0 triggers soft deadline pause right after step 1.
            m1 = _make_tiny_llama(seed=405)
            mx.random.seed(501)
            apply_lora(m1, lora_cfg)
            res1 = train_simpo(
                m1,
                pairs,
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=5e-3,
                    batch_size=2,
                    epochs=2,
                    split_backward=True,
                    seed=7,
                    checkpoint_dir=ckpt_dir,
                    max_hours=0.0,
                ),
                lora_config=lora_cfg,
            )
            self.assertTrue(res1.stopped_at_deadline)
            self.assertEqual(res1.exit_reason, "deadline")
            self.assertIsNotNone(res1.saved_generation)
            self.assertEqual(len(res1.steps), 1)
            st1 = peek_checkpoint(ckpt_dir)
            self.assertEqual(st1.step, 1)
            self.assertFalse(st1.done)

            # Algorithm mismatch guard rejects resuming a SimPO checkpoint as DPO.
            wrong_opt = optim.AdamW(learning_rate=5e-3, bias_correction=True)
            with self.assertRaises(ValueError):
                load_checkpoint(ckpt_dir, m1, wrong_opt, expected_algorithm="dpo")

            # Resume finishes remaining 3 steps cleanly (4 total across 2 epochs).
            m2 = _make_tiny_llama(seed=405)
            mx.random.seed(501)
            apply_lora(m2, lora_cfg)
            res2 = train_simpo(
                m2,
                pairs,
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=5e-3,
                    batch_size=2,
                    epochs=2,
                    split_backward=True,
                    seed=7,
                    checkpoint_dir=ckpt_dir,
                    resume_from=ckpt_dir,
                ),
                lora_config=lora_cfg,
            )
            self.assertFalse(res2.stopped_at_deadline)
            self.assertEqual(res2.exit_reason, "completed")
            self.assertEqual(res2.resumed_from_step, 1)
            self.assertEqual([s.step for s in res2.steps], [2, 3, 4])
            self.assertTrue(peek_checkpoint(ckpt_dir).done)

            # C6/C11: Resuming an already-completed DPO checkpoint skips ref precompute!
            done_dpo_ckpt = tmp_path / "done_dpo"
            dm1 = _make_tiny_llama(seed=406)
            mx.random.seed(502)
            apply_lora(dm1, lora_cfg)
            d_done = train_dpo(
                dm1,
                pairs[:2],
                DPOConfig(
                    beta=0.1,
                    learning_rate=1e-3,
                    batch_size=2,
                    epochs=1,
                    seed=9,
                    checkpoint_dir=done_dpo_ckpt,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(d_done.exit_reason, "completed")
            trained_weights = {
                k: mx.array(v) for k, v in tree_flatten(dm1.trainable_parameters())
            }
            mx.eval(trained_weights)

            dm2 = _make_tiny_llama(seed=406)
            mx.random.seed(999)
            apply_lora(dm2, lora_cfg)
            with patch.object(
                dpo_mod,
                "precompute_ref_logprobs",
                side_effect=AssertionError("should skip ref precompute when done"),
            ):
                d_again = train_dpo(
                    dm2,
                    pairs[:2],
                    DPOConfig(
                        beta=0.1,
                        learning_rate=1e-3,
                        batch_size=2,
                        epochs=1,
                        seed=9,
                        resume_from=done_dpo_ckpt,
                    ),
                    lora_config=lora_cfg,
                )
            self.assertEqual(d_again.exit_reason, "already_completed")
            self.assertEqual(len(d_again.steps), 0)
            self.assertEqual(d_again.resumed_from_step, 1)
            self.assertEqual(d_again.resumed_generation, d_done.saved_generation)
            self.assertIsNone(d_again.saved_generation)
            for k, v in tree_flatten(dm2.trainable_parameters()):
                self.assertTrue(mx.array_equal(v, trained_weights[k]))

            # Partial last window with max_hours=0.0 completes cleanly (no remaining work).
            partial_ckpt = tmp_path / "partial_ckpt"
            pm = _make_tiny_llama(seed=407)
            apply_lora(pm, lora_cfg)
            p_res = train_simpo(
                pm,
                pairs[:1],
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=1e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=1,
                    checkpoint_dir=partial_ckpt,
                    max_hours=0.0,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(p_res.steps), 1)
            self.assertFalse(p_res.stopped_at_deadline)
            self.assertEqual(p_res.exit_reason, "completed")

            # Simultaneous max_steps=1 and max_hours=0.0 prefers max_steps exit.
            sim_ckpt = tmp_path / "sim_ckpt"
            sm = _make_tiny_llama(seed=408)
            apply_lora(sm, lora_cfg)
            s_res = train_simpo(
                sm,
                pairs,
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=1e-3,
                    batch_size=1,
                    epochs=2,
                    max_steps=1,
                    checkpoint_dir=sim_ckpt,
                    max_hours=0.0,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(s_res.steps), 1)
            self.assertFalse(s_res.stopped_at_deadline)
            self.assertEqual(s_res.exit_reason, "max_steps")
            self.assertIsNotNone(s_res.saved_generation)

    def test_adamw_missing_or_corrupted_learning_rate_rejected_preserving_latest(self):
        # H2: Required 'learning_rate' scalar key MUST be validated independently of
        # live optimizer.state for both fixed-LR and scheduled-LR AdamW!
        lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)

        for label, lr_spec in (
            ("fixed_lr", lambda: 1e-3),
            ("scheduled_lr", lambda: optim.cosine_decay(1e-3, 10)),
        ):
            with self.subTest(optimizer_kind=label):
                with tempfile.TemporaryDirectory() as tmpdir:
                    ckpt_dir = Path(tmpdir) / f"ckpt_{label}"
                    model = _make_tiny_llama(seed=430)
                    mx.random.seed(431)
                    apply_lora(model, lora_cfg)
                    opt = optim.AdamW(
                        learning_rate=lr_spec(),
                        weight_decay=0.01,
                        bias_correction=True,
                    )
                    _step_optimizer_once(model, opt)

                    st1 = CheckpointState(
                        algorithm="dpo", step=1, epoch=0, sample_index=1
                    )
                    save_checkpoint(ckpt_dir, model, opt, st1, lora_config=lora_cfg)
                    latest_bytes_before = (ckpt_dir / "LATEST").read_bytes()
                    gen1_name = st1.generation
                    step1_adapters = {
                        k: mx.array(v)
                        for k, v in tree_flatten(model.trainable_parameters())
                    }
                    step1_opt = {k: mx.array(v) for k, v in tree_flatten(opt.state)}
                    mx.eval(step1_adapters, step1_opt)

                    # Pop 'learning_rate' from live opt.state -> MUST reject before
                    # creating any generation or modifying LATEST!
                    saved_lr = opt.state.pop("learning_rate")
                    with self.assertRaises(ValueError):
                        save_checkpoint(
                            ckpt_dir,
                            model,
                            opt,
                            CheckpointState(
                                algorithm="dpo", step=1, epoch=0, sample_index=1
                            ),
                            lora_config=lora_cfg,
                        )
                    self.assertEqual(
                        (ckpt_dir / "LATEST").read_bytes(), latest_bytes_before
                    )

                    # Non-scalar, wrong-dtype, and non-finite learning_rate all rejected!
                    for bad_lr in (
                        mx.array([1e-3], dtype=mx.float32),
                        mx.array(1e-3, dtype=mx.float16),
                        mx.array(float("nan"), dtype=mx.float32),
                    ):
                        opt.state["learning_rate"] = bad_lr
                        with self.assertRaises(ValueError):
                            save_checkpoint(
                                ckpt_dir,
                                model,
                                opt,
                                CheckpointState(
                                    algorithm="dpo", step=1, epoch=0, sample_index=1
                                ),
                                lora_config=lora_cfg,
                            )
                        self.assertEqual(
                            (ckpt_dir / "LATEST").read_bytes(), latest_bytes_before
                        )
                    opt.state["learning_rate"] = saved_lr

                    # Existing generation 1 STILL reloads cleanly onto a fresh AdamW!
                    self.assertEqual(peek_checkpoint(ckpt_dir).generation, gen1_name)
                    fresh_model = _make_tiny_llama(seed=430)
                    mx.random.seed(999)
                    apply_lora(fresh_model, lora_cfg)
                    fresh_opt = optim.AdamW(
                        learning_rate=lr_spec(),
                        weight_decay=0.01,
                        bias_correction=True,
                    )
                    loaded = load_checkpoint(ckpt_dir, fresh_model, fresh_opt)
                    self.assertEqual(loaded.step, 1)
                    self.assertEqual(loaded.generation, gen1_name)
                    for k, v in tree_flatten(fresh_model.trainable_parameters()):
                        self.assertTrue(mx.array_equal(v, step1_adapters[k]))
                    for k, v in tree_flatten(fresh_opt.state):
                        self.assertTrue(mx.array_equal(v, step1_opt[k]))


if __name__ == "__main__":
    unittest.main()
