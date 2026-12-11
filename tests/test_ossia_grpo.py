# Copyright © 2026 midopa-dept

import math
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.models import llama
from mlx_lm.ossia import (
    GRPOConfig,
    LoRAConfig,
    apply_lora,
    arithmetic_verifier,
    compute_group_advantages,
    enable_grad_checkpoint,
    generate_group_rollouts,
    grpo_sequence_loss,
    json_answer_verifier,
    load_verifier,
    schulman_k3_kl,
    train_grpo,
)


class _DummyTokenizer:
    def __init__(self, eos_token_id: int = 2, vocab_size: int = 32):
        self.eos_token_id = eos_token_id
        self.eos_token_ids = {eos_token_id}
        self.bos_token_id = 1
        self.vocab_size = vocab_size
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [3 + (ord(ch) % (self.vocab_size - 4)) for ch in text]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in token_ids:
            if skip_special_tokens and tid in (
                self.bos_token_id,
                *self.eos_token_ids,
            ):
                continue
            out.append(f"t{tid}")
        return " ".join(out)


def _make_tiny_llama(
    seed: int = 0,
    vocab_size: int = 32,
    hidden_size: int = 32,
    num_layers: int = 2,
) -> llama.Model:
    mx.random.seed(seed)
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=hidden_size * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab_size,
    )
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


class TestOssiaGRPO(unittest.TestCase):
    def _enable_grad_checkpoint_with_cleanup(self, model: nn.Module) -> None:
        for layer_cls in {type(layer) for layer in model.layers}:
            self.addCleanup(setattr, layer_cls, "__call__", layer_cls.__call__)
        enable_grad_checkpoint(model)

    def test_group_advantages_normalization_and_zero_std_guard(self):
        adv = compute_group_advantages([0.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(sum(adv), 0.0, delta=1e-6)
        std = math.sqrt(sum(a * a for a in adv) / len(adv))
        self.assertAlmostEqual(std, 1.0, delta=1e-5)
        self.assertGreater(adv[1], 0.0)
        self.assertLess(adv[0], 0.0)

        self.assertEqual(
            compute_group_advantages([1.0, 1.0, 1.0, 1.0]), [0.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual(
            compute_group_advantages([0.0, 0.0, 0.0, 0.0]), [0.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual(
            compute_group_advantages([1.0 / 3.0] * 4), [0.0, 0.0, 0.0, 0.0]
        )

        dr_adv = compute_group_advantages([0.0, 1.0, 0.5, 0.5], scale_rewards=False)
        self.assertEqual(dr_adv, [-0.5, 0.5, 0.0, 0.0])

    def test_schulman_k3_kl_nonnegative_and_exact_gradient(self):
        deltas = mx.array(
            [-10.0, -1.0, -1e-4, 0.0, 1e-4, 0.5, 2.0, 10.0], dtype=mx.float32
        )
        policy_lp = mx.zeros_like(deltas)
        ref_lp = deltas

        k3 = schulman_k3_kl(policy_lp, ref_lp)
        mx.eval(k3)
        vals = k3.tolist()
        for v in vals:
            self.assertTrue(v >= 0.0 and math.isfinite(v))
        self.assertEqual(vals[3], 0.0)

        test_p = mx.array([-2.0, -1.5, -0.5, -3.0], dtype=mx.float32)
        test_r = mx.array([-1.7, -1.5, -1.0, -2.2], dtype=mx.float32)
        _, grad_p = mx.value_and_grad(lambda p: mx.sum(schulman_k3_kl(p, test_r)))(
            test_p
        )
        expected_grad = -mx.expm1(test_r - test_p)
        mx.eval(grad_p, expected_grad)
        max_diff = float(mx.max(mx.abs(grad_p - expected_grad)).item())
        self.assertLess(max_diff, 1e-5)

    def test_grpo_sequence_loss_empty_completion_nan_guard(self):
        policy_lp = mx.array([[-1.0, -2.0, -3.0], [-0.5, -1.5, -2.5]], dtype=mx.float32)
        old_lp = mx.array(policy_lp)
        ref_lp = mx.array([[-1.2, -1.8, -2.9], [-0.6, -1.4, -2.6]], dtype=mx.float32)
        zero_mask = mx.zeros((2, 3), dtype=mx.float32)
        advs = mx.array([1.0, -1.0], dtype=mx.float32)

        def all_empty_fn(p: mx.array) -> mx.array:
            loss, _ = grpo_sequence_loss(
                p, old_lp, ref_lp, zero_mask, advs, kl_beta=0.04
            )
            return loss

        loss_val, grad_val = mx.value_and_grad(all_empty_fn)(policy_lp)
        mx.eval(loss_val, grad_val)
        self.assertEqual(float(loss_val.item()), 0.0)
        self.assertTrue(bool(mx.all(mx.isfinite(grad_val)).item()))
        self.assertEqual(float(mx.max(mx.abs(grad_val)).item()), 0.0)

        mixed_mask = mx.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=mx.float32)
        loss_mixed, m_mixed = grpo_sequence_loss(
            policy_lp, old_lp, ref_lp, mixed_mask, advs, kl_beta=0.04
        )
        loss_single, m_single = grpo_sequence_loss(
            policy_lp[:1],
            old_lp[:1],
            ref_lp[:1],
            mixed_mask[:1],
            advs[:1],
            kl_beta=0.04,
        )
        mx.eval(loss_mixed, loss_single, m_mixed, m_single)
        self.assertAlmostEqual(
            float(loss_mixed.item()), float(loss_single.item()), delta=1e-6
        )
        self.assertAlmostEqual(
            float(m_mixed["kl"].item()),
            float(m_single["kl"].item()),
            delta=1e-6,
        )
        self.assertGreaterEqual(float(m_mixed["kl"].item()), 0.0)

    def test_rollout_preserves_eos_token_and_logprob_even_on_immediate_eos(
        self,
    ):
        class ForcedEOSModel(nn.Module):
            def __init__(
                self,
                vocab_size: int = 32,
                hidden_size: int = 16,
                eos_id: int = 2,
                immediate_eos: bool = True,
            ):
                super().__init__()
                self.vocab_size = vocab_size
                self.eos_id = eos_id
                self.immediate_eos = immediate_eos
                self.base = _make_tiny_llama(
                    seed=301,
                    vocab_size=vocab_size,
                    hidden_size=hidden_size,
                    num_layers=1,
                )
                self.layers = self.base.layers

            def __call__(self, inputs: mx.array, cache=None) -> mx.array:
                logits = self.base(inputs, cache=cache)
                V = logits.shape[-1]
                boost = mx.zeros((V,), dtype=logits.dtype)
                cur_offset = 0
                if cache is not None:
                    off = cache[0].offset
                    cur_offset = (
                        int(off[0].item()) if isinstance(off, mx.array) else int(off)
                    )
                if self.immediate_eos or cur_offset > 4:
                    boost = mx.where(
                        mx.arange(V) == self.eos_id,
                        mx.array(50.0, dtype=logits.dtype),
                        boost,
                    )
                else:
                    boost = mx.where(
                        mx.arange(V) == 5,
                        mx.array(50.0, dtype=logits.dtype),
                        boost,
                    )
                return logits + boost[None, None, :]

        tok = _DummyTokenizer(eos_token_id=2, vocab_size=32)

        m_imm = ForcedEOSModel(eos_id=2, immediate_eos=True)
        rollouts, _ = generate_group_rollouts(
            m_imm,
            tok,
            [[1, 7, 8, 9]],
            group_size=3,
            max_completion_tokens=8,
            temperature=0.0,
        )
        self.assertEqual(len(rollouts), 3)
        for r in rollouts:
            self.assertEqual(r.finish_reason, "stop")
            self.assertEqual(r.completion_ids, [2])
            self.assertEqual(len(r.behavior_logprobs), 1)
            self.assertTrue(math.isfinite(r.behavior_logprobs[0]))
            self.assertLessEqual(r.behavior_logprobs[0], 0.0)
            self.assertEqual(r.text, "")

        m_multi = ForcedEOSModel(eos_id=2, immediate_eos=False)
        rollouts2, _ = generate_group_rollouts(
            m_multi,
            tok,
            [[1, 7, 8, 9]],
            group_size=2,
            max_completion_tokens=8,
            temperature=0.0,
        )
        for r in rollouts2:
            self.assertEqual(r.finish_reason, "stop")
            self.assertEqual(r.completion_ids[-1], 2)
            self.assertGreaterEqual(len(r.completion_ids), 2)
            self.assertEqual(len(r.behavior_logprobs), len(r.completion_ids))
            self.assertIn("t5", r.text)

    def test_shared_prefix_cache_rollout_matches_direct_greedy_forward(self):
        model = _make_tiny_llama(seed=309, vocab_size=32, hidden_size=32)
        model.eval()
        tok = _DummyTokenizer(eos_token_id=2, vocab_size=32)
        prompt = [1, 5, 9, 13, 17]

        rollouts, _ = generate_group_rollouts(
            model,
            tok,
            [prompt],
            group_size=3,
            max_completion_tokens=4,
            temperature=0.0,
        )
        self.assertEqual(len(rollouts), 3)

        seq = list(prompt)
        expected_tokens: list[int] = []
        for _ in range(4):
            logits = model(mx.array([seq], dtype=mx.int32))
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            expected_tokens.append(next_tok)
            seq.append(next_tok)
            if next_tok == 2:
                break

        for r in rollouts:
            self.assertEqual(r.completion_ids, expected_tokens)

    def test_train_grpo_end_to_end_with_native_grad_checkpoint_and_verifier(
        self,
    ):
        model = _make_tiny_llama(seed=305, vocab_size=32, hidden_size=32)
        tok = _DummyTokenizer(eos_token_id=2, vocab_size=32)
        apply_lora(model, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        self._enable_grad_checkpoint_with_cleanup(model)

        dataset = [
            {"prompt": "abc", "target": "t5"},
            {"prompt": "def", "target": "t7"},
        ]

        def verifier(sample: dict, text: str) -> float:
            return 1.0 if (sample["target"] in text or len(text) % 2 == 0) else 0.0

        res = train_grpo(
            model,
            tok,
            dataset,
            verifier,
            GRPOConfig(
                group_size=4,
                max_completion_tokens=8,
                temperature=1.0,
                top_p=1.0,
                kl_beta=0.05,
                num_iterations=2,
                prompts_per_step=1,
                micro_batch_size=2,
                learning_rate=1e-3,
                epochs=1,
                max_steps=2,
                use_chat_template=False,
                seed=7,
            ),
        )
        self.assertEqual(len(res.steps), 2)
        for s in res.steps:
            self.assertTrue(math.isfinite(s.loss))
            self.assertGreaterEqual(s.kl, 0.0)
            self.assertGreater(s.generated_tokens, 0)
            self.assertFalse(s.skipped_update)

    def test_builtin_verifiers(self):
        self.assertEqual(json_answer_verifier({"answer": 42}, '{"answer": 42}'), 1.0)
        self.assertEqual(
            json_answer_verifier({"answer": 42}, 'Result: {"answer": 42}'), 0.6
        )
        self.assertEqual(json_answer_verifier({"answer": 42}, '{"answer": 99}'), 0.25)
        self.assertEqual(json_answer_verifier({"answer": 42}, "not json"), 0.0)

        self.assertEqual(arithmetic_verifier({"answer": 42}, "ANSWER: 42"), 1.0)
        self.assertEqual(arithmetic_verifier({"answer": 42}, "The total is 42."), 0.5)
        self.assertEqual(arithmetic_verifier({"answer": 42}, "no numbers"), 0.0)

        self.assertIs(load_verifier("exact_json"), json_answer_verifier)
        self.assertIs(load_verifier("arithmetic"), arithmetic_verifier)
        with self.assertRaises(ValueError):
            load_verifier("nonexistent_verifier")

    def test_grpo_rejects_nonfinite_verifier_rewards_without_mutating_weights(
        self,
    ):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    compute_group_advantages([0.5, bad_val])

                model = _make_tiny_llama(seed=312, vocab_size=32, hidden_size=32)
                tok = _DummyTokenizer(eos_token_id=2, vocab_size=32)
                apply_lora(
                    model,
                    LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1),
                )
                before = {
                    k: mx.array(v)
                    for k, v in tree_flatten(model.trainable_parameters())
                }
                mx.eval(before)

                with self.assertRaises(ValueError):
                    train_grpo(
                        model,
                        tok,
                        [{"prompt": "abc"}],
                        lambda *_: bad_val,
                        GRPOConfig(
                            group_size=2,
                            max_completion_tokens=2,
                            use_chat_template=False,
                            seed=11,
                        ),
                    )

                after = dict(tree_flatten(model.trainable_parameters()))
                mx.eval(after)
                for k, orig in before.items():
                    self.assertTrue(bool(mx.all(mx.isfinite(after[k])).item()), k)
                    self.assertTrue(mx.array_equal(after[k], orig), k)


if __name__ == "__main__":
    unittest.main()
