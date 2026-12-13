# Copyright © 2026 midopa-dept

import unittest
import warnings

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.models import llama
from mlx_lm.ossia import (
    DPOConfig,
    LoRAConfig,
    PreferencePair,
    SimPOConfig,
    TokenizedSequence,
    apply_lora,
    collate_sequences,
    dpo_loss_and_metrics,
    dpo_step_grads_joint,
    dpo_step_grads_split,
    enable_grad_checkpoint,
    simpo_step_grads_joint,
    simpo_step_grads_split,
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
    ]


class TestOssiaDPOAndSimPO(unittest.TestCase):
    def _enable_grad_checkpoint_with_cleanup(self, model: nn.Module) -> None:
        for layer_cls in {type(layer) for layer in model.layers}:
            self.addCleanup(setattr, layer_cls, "__call__", layer_cls.__call__)
        enable_grad_checkpoint(model)

    def test_dpo_split_backward_matches_joint_backward(self):
        for batch_size in (1, 3):
            for label_smoothing in (0.0, 0.1):
                for length_normalize in (False, True):
                    with self.subTest(
                        batch_size=batch_size,
                        label_smoothing=label_smoothing,
                        length_normalize=length_normalize,
                    ):
                        model = _make_tiny_llama(seed=201)
                        apply_lora(
                            model,
                            LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1),
                        )
                        for _, m in model.named_modules():
                            if _is_lora_adapter(m):
                                m.lora_b = mx.random.normal(m.lora_b.shape) * 0.05
                        mx.eval(model.trainable_parameters())

                        pairs = _make_pairs()[:batch_size]
                        c_toks, c_mask = collate_sequences([p.chosen for p in pairs])
                        r_toks, r_mask = collate_sequences([p.rejected for p in pairs])
                        ref_w = mx.array(
                            [-10.5, -8.2, -11.0][:batch_size], dtype=mx.float32
                        )
                        ref_l = mx.array(
                            [-12.1, -9.0, -9.5][:batch_size], dtype=mx.float32
                        )

                        model.train()
                        j_loss, j_metrics, j_grads = dpo_step_grads_joint(
                            model,
                            c_toks,
                            c_mask,
                            r_toks,
                            r_mask,
                            ref_w,
                            ref_l,
                            beta=0.15,
                            label_smoothing=label_smoothing,
                            length_normalize=length_normalize,
                        )
                        mx.eval(j_loss, j_metrics, j_grads)

                        s_loss, s_metrics, s_grads = dpo_step_grads_split(
                            model,
                            c_toks,
                            c_mask,
                            r_toks,
                            r_mask,
                            ref_w,
                            ref_l,
                            beta=0.15,
                            label_smoothing=label_smoothing,
                            length_normalize=length_normalize,
                        )
                        mx.eval(s_loss, s_metrics, s_grads)

                        self.assertAlmostEqual(
                            float(j_loss.item()),
                            float(s_loss.item()),
                            delta=1e-5,
                        )
                        for k in (
                            "chosen_reward",
                            "rejected_reward",
                            "margin",
                            "accuracy",
                        ):
                            self.assertAlmostEqual(
                                float(j_metrics[k].item()),
                                float(s_metrics[k].item()),
                                delta=1e-5,
                            )

                        for (k1, g1), (k2, g2) in zip(
                            tree_flatten(j_grads), tree_flatten(s_grads)
                        ):
                            self.assertEqual(k1, k2)
                            diff = float(mx.max(mx.abs(g1 - g2)).item())
                            self.assertLess(
                                diff,
                                1e-4,
                                f"DPO split vs joint mismatch on {k1}: {diff}",
                            )

    def test_simpo_split_backward_matches_joint_backward(self):
        for label_smoothing in (0.0, 0.1):
            with self.subTest(label_smoothing=label_smoothing):
                model = _make_tiny_llama(seed=202)
                apply_lora(
                    model,
                    LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1),
                )
                for _, m in model.named_modules():
                    if _is_lora_adapter(m):
                        m.lora_b = mx.random.normal(m.lora_b.shape) * 0.05
                mx.eval(model.trainable_parameters())

                pairs = _make_pairs()
                c_toks, c_mask = collate_sequences([p.chosen for p in pairs])
                r_toks, r_mask = collate_sequences([p.rejected for p in pairs])

                model.train()
                j_loss, j_metrics, j_grads = simpo_step_grads_joint(
                    model,
                    c_toks,
                    c_mask,
                    r_toks,
                    r_mask,
                    beta=2.0,
                    gamma=1.0,
                    label_smoothing=label_smoothing,
                )
                s_loss, s_metrics, s_grads = simpo_step_grads_split(
                    model,
                    c_toks,
                    c_mask,
                    r_toks,
                    r_mask,
                    beta=2.0,
                    gamma=1.0,
                    label_smoothing=label_smoothing,
                )
                mx.eval(j_loss, j_metrics, j_grads, s_loss, s_metrics, s_grads)

                self.assertAlmostEqual(
                    float(j_loss.item()), float(s_loss.item()), delta=1e-5
                )
                for (k1, g1), (k2, g2) in zip(
                    tree_flatten(j_grads), tree_flatten(s_grads)
                ):
                    self.assertEqual(k1, k2)
                    diff = float(mx.max(mx.abs(g1 - g2)).item())
                    self.assertLess(
                        diff,
                        1e-4,
                        f"SimPO split vs joint mismatch on {k1}: {diff}",
                    )

    def test_train_dpo_and_simpo_reduce_loss_and_increase_margin(self):
        pairs = _make_pairs()

        dpo_model = _make_tiny_llama(seed=203)
        apply_lora(
            dpo_model,
            LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1),
        )
        self._enable_grad_checkpoint_with_cleanup(dpo_model)
        dpo_res = train_dpo(
            dpo_model,
            pairs,
            DPOConfig(
                beta=0.2,
                learning_rate=5e-3,
                batch_size=3,
                epochs=8,
                split_backward=True,
            ),
        )
        self.assertEqual(len(dpo_res.steps), 8)
        self.assertLess(dpo_res.final_loss, dpo_res.initial_loss)
        self.assertGreater(dpo_res.final_margin, dpo_res.initial_margin)

        simpo_model = _make_tiny_llama(seed=203)
        apply_lora(
            simpo_model,
            LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1),
        )
        simpo_res = train_simpo(
            simpo_model,
            pairs,
            SimPOConfig(
                beta=2.0,
                gamma=1.0,
                learning_rate=5e-3,
                batch_size=3,
                epochs=8,
                split_backward=True,
            ),
        )
        self.assertEqual(len(simpo_res.steps), 8)
        self.assertLess(simpo_res.final_loss, simpo_res.initial_loss)
        self.assertGreater(simpo_res.final_margin, simpo_res.initial_margin)

    def test_split_backward_warns_when_lora_dropout_nonzero(self):
        model = _make_tiny_llama(seed=204)
        apply_lora(model, LoRAConfig(rank=4, scale=2.0, dropout=0.1, num_layers=-1))
        pairs = _make_pairs()[:1]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            train_simpo(
                model,
                pairs,
                SimPOConfig(
                    beta=2.0,
                    gamma=1.0,
                    learning_rate=1e-4,
                    batch_size=1,
                    epochs=1,
                    max_steps=1,
                    split_backward=True,
                ),
            )
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_rpo_alpha_zero_identity_and_positive_nll_and_deltas(self):
        pi_w = mx.array([-6.0, -4.0], dtype=mx.float32)
        pi_l = mx.array([-8.0, -5.0], dtype=mx.float32)
        ref_w = mx.array([-5.0, -4.5], dtype=mx.float32)
        ref_l = mx.array([-7.5, -4.0], dtype=mx.float32)
        mean_w = mx.array([-1.5, -1.0], dtype=mx.float32)

        loss0, m0 = dpo_loss_and_metrics(
            pi_w,
            pi_l,
            ref_w,
            ref_l,
            beta=0.1,
            rpo_alpha=0.0,
            policy_chosen_mean_logps=mean_w,
        )
        loss_default, m_default = dpo_loss_and_metrics(
            pi_w, pi_l, ref_w, ref_l, beta=0.1
        )
        loss_rpo, m_rpo = dpo_loss_and_metrics(
            pi_w,
            pi_l,
            ref_w,
            ref_l,
            beta=0.1,
            rpo_alpha=0.5,
            policy_chosen_mean_logps=mean_w,
        )
        mx.eval(loss0, m0, loss_default, m_default, loss_rpo, m_rpo)

        # rpo_alpha=0 is exact identity with standard DPO
        self.assertAlmostEqual(
            float(loss0.item()), float(loss_default.item()), delta=1e-6
        )
        # chosen_delta and rejected_delta match mean(policy - ref)
        self.assertAlmostEqual(
            float(m0["chosen_delta"].item()),
            float(mx.mean(pi_w - ref_w).item()),
            delta=1e-6,
        )
        self.assertAlmostEqual(
            float(m0["rejected_delta"].item()),
            float(mx.mean(pi_l - ref_l).item()),
            delta=1e-6,
        )
        # rpo_alpha > 0 adds rpo_alpha * mean(-policy_chosen_mean_logps)
        expected_nll = float(mx.mean(-mean_w).item())
        self.assertAlmostEqual(
            float(m_rpo["nll_loss"].item()), expected_nll, delta=1e-6
        )
        self.assertAlmostEqual(
            float(loss_rpo.item()),
            float(loss0.item()) + 0.5 * expected_nll,
            delta=1e-5,
        )

        with self.assertRaises(ValueError):
            dpo_loss_and_metrics(pi_w, pi_l, ref_w, ref_l, rpo_alpha=-0.1)

        # Split vs joint gradient parity with rpo_alpha > 0 across length_normalize
        pairs = _make_pairs()
        c_toks, c_mask = collate_sequences([p.chosen for p in pairs])
        r_toks, r_mask = collate_sequences([p.rejected for p in pairs])
        ref_w3 = mx.array([-10.5, -8.2, -11.0], dtype=mx.float32)
        ref_l3 = mx.array([-12.1, -9.0, -9.5], dtype=mx.float32)

        for length_normalize in (False, True):
            with self.subTest(length_normalize=length_normalize):
                model = _make_tiny_llama(seed=215)
                apply_lora(
                    model, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)
                )
                for _, m in model.named_modules():
                    if _is_lora_adapter(m):
                        m.lora_b = mx.random.normal(m.lora_b.shape) * 0.05
                mx.eval(model.trainable_parameters())

                model.train()
                j_loss, j_m, j_g = dpo_step_grads_joint(
                    model,
                    c_toks,
                    c_mask,
                    r_toks,
                    r_mask,
                    ref_w3,
                    ref_l3,
                    beta=0.15,
                    label_smoothing=0.05,
                    length_normalize=length_normalize,
                    rpo_alpha=0.75,
                )
                s_loss, s_m, s_g = dpo_step_grads_split(
                    model,
                    c_toks,
                    c_mask,
                    r_toks,
                    r_mask,
                    ref_w3,
                    ref_l3,
                    beta=0.15,
                    label_smoothing=0.05,
                    length_normalize=length_normalize,
                    rpo_alpha=0.75,
                )
                mx.eval(j_loss, j_m, j_g, s_loss, s_m, s_g)
                self.assertAlmostEqual(
                    float(j_loss.item()), float(s_loss.item()), delta=1e-5
                )
                for key in ("chosen_delta", "rejected_delta", "nll_loss", "margin"):
                    self.assertAlmostEqual(
                        float(j_m[key].item()), float(s_m[key].item()), delta=1e-5
                    )
                for (k1, g1), (k2, g2) in zip(tree_flatten(j_g), tree_flatten(s_g)):
                    self.assertEqual(k1, k2)
                    self.assertLess(float(mx.max(mx.abs(g1 - g2)).item()), 1e-4, k1)

        # CLI --rpo-alpha parses cleanly and StepMetrics records deltas during train_dpo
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
                "--rpo-alpha",
                "1.0",
            ]
        )
        self.assertEqual(parsed.rpo_alpha, 1.0)

        rpo_model = _make_tiny_llama(seed=216)
        apply_lora(rpo_model, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        res = train_dpo(
            rpo_model,
            pairs,
            DPOConfig(
                beta=0.2,
                rpo_alpha=1.0,
                learning_rate=5e-3,
                batch_size=3,
                epochs=4,
                split_backward=True,
            ),
        )
        self.assertEqual(len(res.steps), 4)
        self.assertLess(res.final_loss, res.initial_loss)
        self.assertGreater(res.steps[-1].chosen_delta, 0.0)
        self.assertGreater(res.steps[-1].nll_loss, 0.0)


if __name__ == "__main__":
    unittest.main()
