# Copyright © 2026 midopa-dept

import unittest
import warnings

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.models import llama, qwen3_5
from mlx_lm.ossia import (
    DPOConfig,
    LoRAConfig,
    PreferencePair,
    SimPOConfig,
    TokenizedSequence,
    apply_lora,
    capture_mlx_rng_state,
    collate_sequences,
    dpo_loss_and_metrics,
    dpo_step_grads_joint,
    dpo_step_grads_split,
    enable_grad_checkpoint,
    response_span_from_sequences,
    restore_mlx_rng_state,
    simpo_loss_and_metrics,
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
        with self.assertRaises(ValueError):
            dpo_loss_and_metrics(pi_w, pi_l, ref_w, ref_l, rpo_alpha=float("nan"))
        with self.assertRaises(ValueError):
            dpo_loss_and_metrics(pi_w, pi_l, ref_w, ref_l, label_smoothing=-0.05)
        with self.assertRaises(ValueError):
            dpo_loss_and_metrics(pi_w, pi_l, ref_w, ref_l, label_smoothing=1.5)
        with self.assertRaises(ValueError):
            dpo_loss_and_metrics(pi_w, pi_l, ref_w, ref_l, rpo_alpha=0.5)
        with self.assertRaises(ValueError):
            simpo_loss_and_metrics(mean_w, mean_w, label_smoothing=-0.1)

        # SimPO omits displacement placeholders (N/A on StepMetrics).
        _, simpo_m = simpo_loss_and_metrics(mean_w, mean_w - 0.5)
        self.assertNotIn("chosen_delta", simpo_m)
        self.assertNotIn("rejected_delta", simpo_m)

        # Split vs joint gradient parity with rpo_alpha > 0 across length_normalize
        # using mixed-length real response spans and full key-set validation.
        pairs = _make_pairs()
        c_toks, c_mask = collate_sequences([p.chosen for p in pairs])
        r_toks, r_mask = collate_sequences([p.rejected for p in pairs])
        c_span = response_span_from_sequences([p.chosen for p in pairs])
        r_span = response_span_from_sequences([p.rejected for p in pairs])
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
                    chosen_span=c_span,
                    rejected_span=r_span,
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
                    chosen_span=c_span,
                    rejected_span=r_span,
                )
                mx.eval(j_loss, j_m, j_g, s_loss, s_m, s_g)
                self.assertAlmostEqual(
                    float(j_loss.item()), float(s_loss.item()), delta=1e-5
                )
                for key in ("chosen_delta", "rejected_delta", "nll_loss", "margin"):
                    self.assertAlmostEqual(
                        float(j_m[key].item()), float(s_m[key].item()), delta=1e-5
                    )
                j_flat = dict(tree_flatten(j_g))
                s_flat = dict(tree_flatten(s_g))
                self.assertEqual(set(j_flat.keys()), set(s_flat.keys()))
                for k in sorted(j_flat):
                    self.assertLess(
                        float(mx.max(mx.abs(j_flat[k] - s_flat[k])).item()), 1e-4, k
                    )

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
        self.assertIsNotNone(res.steps[-1].chosen_delta)
        self.assertGreater(res.steps[-1].chosen_delta, 0.0)
        self.assertIsNotNone(res.steps[-1].nll_loss)
        self.assertGreater(res.steps[-1].nll_loss, 0.0)

        # SimPO StepMetrics reports chosen_delta / rejected_delta as None (N/A).
        simpo_model = _make_tiny_llama(seed=216)
        apply_lora(
            simpo_model, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)
        )
        simpo_res = train_simpo(
            simpo_model,
            pairs,
            SimPOConfig(
                beta=2.0, gamma=1.0, learning_rate=1e-3, batch_size=3, epochs=1
            ),
        )
        self.assertIsNone(simpo_res.steps[0].chosen_delta)
        self.assertIsNone(simpo_res.steps[0].rejected_delta)
        self.assertIsNotNone(simpo_res.steps[0].nll_loss)

    def test_dpo_config_v01_positional_constructor_compatibility(self):
        # C7: 3rd positional arg MUST remain learning_rate (never rpo_alpha).
        cfg = DPOConfig(0.1, 0.0, 0.001)
        self.assertEqual(cfg.beta, 0.1)
        self.assertEqual(cfg.label_smoothing, 0.0)
        self.assertEqual(cfg.learning_rate, 0.001)
        self.assertEqual(cfg.rpo_alpha, 0.0)

    def test_split_mode_matches_joint_on_mode_dependent_gdn_and_dropout(self):
        # C4a: Mode-dependent fixture whose train() vs eval() forwards diverge.
        class ModeDependentLM(nn.Module):
            def __init__(self, base: llama.Model):
                super().__init__()
                self.base = base

            def __call__(self, inputs: mx.array) -> mx.array:
                logits = self.base(inputs)
                return logits * 1.5 if self.training else logits * 0.5

        base = _make_tiny_llama(seed=220)
        apply_lora(base, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        for _, m in base.named_modules():
            if _is_lora_adapter(m):
                m.lora_b = mx.random.normal(m.lora_b.shape) * 0.05
        mx.eval(base.trainable_parameters())
        md_model = ModeDependentLM(base)
        md_model.train()

        pairs = _make_pairs()
        c_toks, c_mask = collate_sequences([p.chosen for p in pairs])
        r_toks, r_mask = collate_sequences([p.rejected for p in pairs])
        c_span = response_span_from_sequences([p.chosen for p in pairs])
        r_span = response_span_from_sequences([p.rejected for p in pairs])
        ref_w = mx.array([-10.5, -8.2, -11.0], dtype=mx.float32)
        ref_l = mx.array([-12.1, -9.0, -9.5], dtype=mx.float32)

        j_loss, _, j_g = dpo_step_grads_joint(
            md_model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            ref_w,
            ref_l,
            beta=0.2,
            rpo_alpha=0.5,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        s_loss, _, s_g = dpo_step_grads_split(
            md_model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            ref_w,
            ref_l,
            beta=0.2,
            rpo_alpha=0.5,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        mx.eval(j_loss, j_g, s_loss, s_g)
        self.assertAlmostEqual(float(j_loss.item()), float(s_loss.item()), delta=1e-5)
        for (k1, g1), (k2, g2) in zip(tree_flatten(j_g), tree_flatten(s_g)):
            self.assertEqual(k1, k2)
            self.assertLess(float(mx.max(mx.abs(g1 - g2)).item()), 1e-4, k1)

        sj_loss, _, sj_g = simpo_step_grads_joint(
            md_model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        ss_loss, _, ss_g = simpo_step_grads_split(
            md_model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        mx.eval(sj_loss, sj_g, ss_loss, ss_g)
        self.assertAlmostEqual(float(sj_loss.item()), float(ss_loss.item()), delta=1e-5)
        for (k1, g1), (k2, g2) in zip(tree_flatten(sj_g), tree_flatten(ss_g)):
            self.assertEqual(k1, k2)
            self.assertLess(float(mx.max(mx.abs(g1 - g2)).item()), 1e-4, k1)

        # C4b: Real tiny Qwen3.5 Gated DeltaNet model with actual response spans.
        mx.random.seed(221)
        q35 = qwen3_5.Model(
            qwen3_5.ModelArgs(
                model_type="qwen3_5",
                text_config={
                    "model_type": "qwen3_5",
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": 64,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                    "linear_conv_kernel_dim": 4,
                    "full_attention_interval": 2,
                    "tie_word_embeddings": False,
                },
            )
        )
        apply_lora(q35, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        for _, m in q35.named_modules():
            if _is_lora_adapter(m):
                m.lora_b = mx.random.normal(m.lora_b.shape) * 0.05
        mx.eval(q35.trainable_parameters())
        q35.train()

        qj_loss, _, qj_g = dpo_step_grads_joint(
            q35,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            ref_w,
            ref_l,
            beta=0.15,
            rpo_alpha=0.5,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        qs_loss, _, qs_g = dpo_step_grads_split(
            q35,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            ref_w,
            ref_l,
            beta=0.15,
            rpo_alpha=0.5,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        mx.eval(qj_loss, qj_g, qs_loss, qs_g)
        self.assertAlmostEqual(float(qj_loss.item()), float(qs_loss.item()), delta=1e-5)
        qj_flat = dict(tree_flatten(qj_g))
        qs_flat = dict(tree_flatten(qs_g))
        self.assertEqual(set(qj_flat.keys()), set(qs_flat.keys()))
        for k in sorted(qj_flat):
            self.assertLess(
                float(mx.max(mx.abs(qj_flat[k] - qs_flat[k])).item()), 1e-4, k
            )

        # C4c: Nonzero LoRA dropout matches joint via per-branch MLX RNG replay.
        drop_model = _make_tiny_llama(seed=222)
        apply_lora(
            drop_model, LoRAConfig(rank=4, scale=2.0, dropout=0.25, num_layers=-1)
        )
        for _, m in drop_model.named_modules():
            if _is_lora_adapter(m):
                m.lora_b = mx.random.normal(m.lora_b.shape) * 0.1
        mx.eval(drop_model.trainable_parameters())
        drop_model.train()

        mx.random.seed(999)
        rng0 = capture_mlx_rng_state()
        dj_loss, _, dj_g = dpo_step_grads_joint(
            drop_model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            ref_w,
            ref_l,
            beta=0.2,
            rpo_alpha=0.5,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        mx.eval(dj_loss, dj_g)
        rng_after_joint = capture_mlx_rng_state()

        restore_mlx_rng_state(rng0)
        ds_loss, _, ds_g = dpo_step_grads_split(
            drop_model,
            c_toks,
            c_mask,
            r_toks,
            r_mask,
            ref_w,
            ref_l,
            beta=0.2,
            rpo_alpha=0.5,
            chosen_span=c_span,
            rejected_span=r_span,
        )
        mx.eval(ds_loss, ds_g)
        rng_after_split = capture_mlx_rng_state()

        self.assertEqual(rng_after_joint, rng_after_split)
        self.assertAlmostEqual(float(dj_loss.item()), float(ds_loss.item()), delta=1e-5)
        for (k1, g1), (k2, g2) in zip(tree_flatten(dj_g), tree_flatten(ds_g)):
            self.assertEqual(k1, k2)
            self.assertLess(float(mx.max(mx.abs(g1 - g2)).item()), 1e-4, k1)

    def test_unequal_microbatch_accumulation_matches_single_full_batch(self):
        # C8: batch 2 + batch 1 accumulation MUST match single batch 3 on BOTH
        # gradients/weights AND displacement/loss telemetry.
        pairs = _make_pairs()
        lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)

        def _init_model() -> llama.Model:
            m = _make_tiny_llama(seed=230)
            mx.random.seed(231)
            apply_lora(m, lora_cfg)
            for _, mod in m.named_modules():
                if _is_lora_adapter(mod):
                    mod.lora_b = mx.random.normal(mod.lora_b.shape) * 0.05
            mx.eval(m.trainable_parameters())
            return m

        m_full = _init_model()
        m_accum = _init_model()

        # Assign distinct ref logprobs so deltas across the 3 pairs are unequal.
        pairs_with_ref = [
            PreferencePair(
                chosen=pairs[0].chosen,
                rejected=pairs[0].rejected,
                ref_chosen_logp=-10.0,
                ref_rejected_logp=-12.0,
            ),
            PreferencePair(
                chosen=pairs[1].chosen,
                rejected=pairs[1].rejected,
                ref_chosen_logp=-8.0,
                ref_rejected_logp=-9.0,
            ),
            PreferencePair(
                chosen=pairs[2].chosen,
                rejected=pairs[2].rejected,
                ref_chosen_logp=-15.0,
                ref_rejected_logp=-6.0,
            ),
        ]

        res_full = train_dpo(
            m_full,
            pairs_with_ref,
            DPOConfig(
                beta=0.15,
                learning_rate=5e-3,
                batch_size=3,
                grad_accum_steps=1,
                epochs=1,
                split_backward=True,
                seed=11,
                rpo_alpha=0.5,
            ),
            precompute_ref=False,
        )
        res_accum = train_dpo(
            m_accum,
            pairs_with_ref,
            DPOConfig(
                beta=0.15,
                learning_rate=5e-3,
                batch_size=2,
                grad_accum_steps=2,
                epochs=1,
                split_backward=True,
                seed=11,
                rpo_alpha=0.5,
            ),
            precompute_ref=False,
        )

        self.assertEqual(len(res_full.steps), 1)
        self.assertEqual(len(res_accum.steps), 1)
        sf, sa = res_full.steps[0], res_accum.steps[0]
        for attr in (
            "loss",
            "chosen_reward",
            "rejected_reward",
            "chosen_delta",
            "rejected_delta",
            "nll_loss",
            "margin",
            "accuracy",
            "grad_norm",
        ):
            self.assertAlmostEqual(
                getattr(sf, attr), getattr(sa, attr), delta=1e-4, msg=attr
            )

        for (k1, v1), (k2, v2) in zip(
            tree_flatten(m_full.trainable_parameters()),
            tree_flatten(m_accum.trainable_parameters()),
        ):
            self.assertEqual(k1, k2)
            self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-5, k1)

    def test_grad_checkpoint_with_nonzero_dropout_fails_closed(self):
        # R2-5 (C4): mx.checkpoint recomputes forwards without capturing an RNG key,
        # so grad_checkpoint + nonzero dropout MUST fail closed in both split & joint modes.
        pairs = _make_pairs()[:2]
        c_toks, c_mask = collate_sequences([p.chosen for p in pairs])
        r_toks, r_mask = collate_sequences([p.rejected for p in pairs])
        ref_w = mx.array([-10.5, -8.2], dtype=mx.float32)
        ref_l = mx.array([-12.1, -9.0], dtype=mx.float32)

        # Case A: LoRA dropout + grad_checkpoint
        m_lora = _make_tiny_llama(seed=240)
        apply_lora(m_lora, LoRAConfig(rank=4, scale=2.0, dropout=0.2, num_layers=-1))
        self._enable_grad_checkpoint_with_cleanup(m_lora)
        m_lora.train()

        with self.assertRaises(ValueError):
            dpo_step_grads_split(m_lora, c_toks, c_mask, r_toks, r_mask, ref_w, ref_l)
        with self.assertRaises(ValueError):
            dpo_step_grads_joint(m_lora, c_toks, c_mask, r_toks, r_mask, ref_w, ref_l)
        with self.assertRaises(ValueError):
            simpo_step_grads_split(m_lora, c_toks, c_mask, r_toks, r_mask)
        with self.assertRaises(ValueError):
            simpo_step_grads_joint(m_lora, c_toks, c_mask, r_toks, r_mask)
        with self.assertRaises(ValueError):
            train_dpo(m_lora, pairs, DPOConfig(split_backward=True, epochs=1))
        with self.assertRaises(ValueError):
            train_dpo(m_lora, pairs, DPOConfig(split_backward=False, epochs=1))
        with self.assertRaises(ValueError):
            train_simpo(m_lora, pairs, SimPOConfig(split_backward=True, epochs=1))
        with self.assertRaises(ValueError):
            train_simpo(m_lora, pairs, SimPOConfig(split_backward=False, epochs=1))

        # Case B: Standalone nn.Dropout + grad_checkpoint (even when LoRA dropout=0.0!)
        class WrapperWithDropout(nn.Module):
            def __init__(self, base: llama.Model):
                super().__init__()
                self.base = base
                self.extra_drop = nn.Dropout(0.15)

            def __call__(self, inputs: mx.array) -> mx.array:
                return self.extra_drop(self.base(inputs))

        m_base = _make_tiny_llama(seed=241)
        apply_lora(m_base, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        self._enable_grad_checkpoint_with_cleanup(m_base)
        wrapped = WrapperWithDropout(m_base)
        wrapped.train()
        with self.assertRaises(ValueError):
            dpo_step_grads_split(wrapped, c_toks, c_mask, r_toks, r_mask, ref_w, ref_l)
        with self.assertRaises(ValueError):
            dpo_step_grads_joint(wrapped, c_toks, c_mask, r_toks, r_mask, ref_w, ref_l)
        with self.assertRaises(ValueError):
            simpo_step_grads_split(wrapped, c_toks, c_mask, r_toks, r_mask)
        with self.assertRaises(ValueError):
            simpo_step_grads_joint(wrapped, c_toks, c_mask, r_toks, r_mask)


if __name__ == "__main__":
    unittest.main()
