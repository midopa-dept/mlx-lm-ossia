# Copyright © 2026 midopa-dept

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from mlx_lm.models import llama
from mlx_lm.ossia import (
    CheckpointState,
    DPOConfig,
    LoRAConfig,
    PreferencePair,
    SimPOConfig,
    TokenizedSequence,
    apply_lora,
    load_checkpoint,
)
from mlx_lm.ossia import logprobs as logprobs_mod
from mlx_lm.ossia import (
    precompute_ref_logprobs,
    save_checkpoint,
    train_dpo,
    train_simpo,
)
from mlx_lm.ossia.cli import build_parser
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


def _make_pairs() -> list[PreferencePair]:
    return [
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
    ]


class TestOssiaRefCacheAndCheckpoints(unittest.TestCase):
    def test_ref_logprob_cache_hit_and_hash_mismatch(self):
        model = _make_tiny_llama(seed=401)
        apply_lora(model, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        pairs = _make_pairs()

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "ref_cache.json"

            # First run computes and writes cache.
            first = precompute_ref_logprobs(
                model, pairs, batch_size=2, cache_path=cache_path
            )
            self.assertTrue(cache_path.is_file())
            self.assertEqual(len(first), len(pairs))

            # Second run hits cache with 0 forward passes.
            with patch.object(
                logprobs_mod,
                "sequence_logprobs",
                side_effect=AssertionError("should not run forward on cache hit"),
            ):
                cached = precompute_ref_logprobs(
                    model, pairs, batch_size=2, cache_path=cache_path
                )
            self.assertEqual(cached, first)

            # Mutating pairs triggers hash mismatch in strict mode.
            altered_pairs = list(pairs[:-1])
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model, altered_pairs, batch_size=2, cache_path=cache_path
                )

            # Changing length_normalize triggers hash mismatch.
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model,
                    pairs,
                    batch_size=2,
                    length_normalize=True,
                    cache_path=cache_path,
                )

            # Changing SFT adapter weights with disable_lora=False invalidates cache.
            sft_cache = Path(tmpdir) / "sft_ref_cache.json"
            sft_refs = precompute_ref_logprobs(
                model, pairs, batch_size=2, disable_lora=False, cache_path=sft_cache
            )
            self.assertEqual(len(sft_refs), len(pairs))
            for _, m in model.named_modules():
                if _is_lora_adapter(m):
                    m.lora_b = mx.full(m.lora_b.shape, 0.2, dtype=m.lora_b.dtype)
            mx.eval(model.trainable_parameters())
            with self.assertRaises(ValueError):
                precompute_ref_logprobs(
                    model, pairs, batch_size=2, disable_lora=False, cache_path=sft_cache
                )

            # recompute_on_mismatch=True refreshes cache cleanly.
            refreshed = precompute_ref_logprobs(
                model,
                altered_pairs,
                batch_size=2,
                cache_path=cache_path,
                recompute_on_mismatch=True,
            )
            self.assertEqual(len(refreshed), len(altered_pairs))

    def test_dpo_save_and_resume_exact_parity(self):
        pairs = _make_pairs()
        lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)

        # Uninterrupted 4-step baseline (batch_size=1, grad_accum=2 -> 2 steps/epoch * 2 epochs = 4 steps).
        baseline_model = _make_tiny_llama(seed=402)
        apply_lora(baseline_model, lora_cfg)
        baseline_res = train_dpo(
            baseline_model,
            pairs,
            DPOConfig(
                beta=0.2,
                rpo_alpha=0.25,
                learning_rate=5e-3,
                batch_size=1,
                grad_accum_steps=2,
                epochs=2,
                split_backward=True,
                seed=19,
            ),
        )
        self.assertEqual(len(baseline_res.steps), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            ckpt_dir = tmp_path / "ckpt"
            ref_cache = tmp_path / "refs.json"

            # Phase 1: run 2 steps and save checkpoint at step 2.
            part1_model = _make_tiny_llama(seed=402)
            apply_lora(part1_model, lora_cfg)
            part1_res = train_dpo(
                part1_model,
                pairs,
                DPOConfig(
                    beta=0.2,
                    rpo_alpha=0.25,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    max_steps=2,
                    split_backward=True,
                    seed=19,
                    ref_cache_path=ref_cache,
                    checkpoint_dir=ckpt_dir,
                    save_every_steps=2,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(len(part1_res.steps), 2)
            self.assertTrue((ckpt_dir / "adapters.safetensors").is_file())
            self.assertTrue((ckpt_dir / "optimizer.safetensors").is_file())
            self.assertTrue((ckpt_dir / "trainer_state.json").is_file())
            self.assertTrue((ckpt_dir / "adapter_config.json").is_file())

            state_json = json.loads((ckpt_dir / "trainer_state.json").read_text())
            self.assertEqual(state_json["step"], 2)
            self.assertFalse(state_json["done"])

            # Phase 2: resume onto a fresh identical base + LoRA model using the cached ref logprobs.
            part2_model = _make_tiny_llama(seed=402)
            apply_lora(part2_model, lora_cfg)
            part2_res = train_dpo(
                part2_model,
                pairs,
                DPOConfig(
                    beta=0.2,
                    rpo_alpha=0.25,
                    learning_rate=5e-3,
                    batch_size=1,
                    grad_accum_steps=2,
                    epochs=2,
                    split_backward=True,
                    seed=19,
                    ref_cache_path=ref_cache,
                    checkpoint_dir=ckpt_dir,
                    resume_from=ckpt_dir,
                ),
                lora_config=lora_cfg,
            )
            self.assertEqual(part2_res.resumed_from_step, 2)
            self.assertEqual([s.step for s in part2_res.steps], [3, 4])

            # Losses, margins, and deltas on steps 3 and 4 match uninterrupted baseline!
            for s_base, s_res in zip(baseline_res.steps[2:], part2_res.steps):
                self.assertAlmostEqual(s_base.loss, s_res.loss, delta=1e-5)
                self.assertAlmostEqual(s_base.margin, s_res.margin, delta=1e-5)
                self.assertAlmostEqual(
                    s_base.chosen_delta, s_res.chosen_delta, delta=1e-5
                )

            # Final LoRA parameters match uninterrupted baseline!
            for (k1, v1), (k2, v2) in zip(
                tree_flatten(baseline_model.trainable_parameters()),
                tree_flatten(part2_model.trainable_parameters()),
            ):
                self.assertEqual(k1, k2)
                self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-5, k1)

    def test_max_hours_graceful_checkpoint_exit_and_resume_simpo(self):
        pairs = _make_pairs()
        lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "simpo_ckpt"
            model = _make_tiny_llama(seed=405)
            apply_lora(model, lora_cfg)

            # max_hours=0.0 triggers graceful checkpoint right after step 1.
            res1 = train_simpo(
                model,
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
            self.assertEqual(len(res1.steps), 1)

            state = json.loads((ckpt_dir / "trainer_state.json").read_text())
            self.assertEqual(state["step"], 1)
            self.assertFalse(state["done"])

            # Algorithm mismatch guard rejects resuming a SimPO checkpoint as DPO.
            wrong_opt = optim.AdamW(learning_rate=1e-3, bias_correction=True)
            with self.assertRaises(ValueError):
                load_checkpoint(ckpt_dir, model, wrong_opt, expected_algorithm="dpo")

            # Resume finishes remaining 3 steps cleanly (4 total across 2 epochs).
            model2 = _make_tiny_llama(seed=405)
            apply_lora(model2, lora_cfg)
            res2 = train_simpo(
                model2,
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
            self.assertEqual(res2.resumed_from_step, 1)
            self.assertEqual([s.step for s in res2.steps], [2, 3, 4])

            final_state = json.loads((ckpt_dir / "trainer_state.json").read_text())
            self.assertTrue(final_state["done"])
            self.assertEqual(final_state["step"], 4)

    def test_save_checkpoint_rejects_nonfinite_weights_and_cli_flags(self):
        model = _make_tiny_llama(seed=406)
        apply_lora(model, LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1))
        for _, m in model.named_modules():
            if _is_lora_adapter(m):
                m.lora_b = mx.full(m.lora_b.shape, float("nan"), dtype=m.lora_b.dtype)
                break
        mx.eval(model.trainable_parameters())
        opt = optim.AdamW(learning_rate=1e-3, bias_correction=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                save_checkpoint(
                    Path(tmpdir) / "bad_ckpt",
                    model,
                    opt,
                    CheckpointState(algorithm="dpo", step=1, epoch=0, sample_index=1),
                )

        parser = build_parser()
        parsed = parser.parse_args(
            [
                "dpo",
                "--model",
                "org/model",
                "--data",
                "d.jsonl",
                "--output",
                "out",
                "--ref-cache",
                "ref.json",
                "--checkpoint-dir",
                "ckpt",
                "--save-every-steps",
                "10",
                "--resume-from",
                "ckpt",
                "--max-hours",
                "7.2",
            ]
        )
        self.assertEqual(parsed.ref_cache, "ref.json")
        self.assertEqual(parsed.checkpoint_dir, "ckpt")
        self.assertEqual(parsed.save_every_steps, 10)
        self.assertEqual(parsed.resume_from, "ckpt")
        self.assertEqual(parsed.max_hours, 7.2)


if __name__ == "__main__":
    unittest.main()
