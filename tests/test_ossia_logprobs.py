# Copyright © 2026 midopa-dept

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm import utils as mlx_utils
from mlx_lm.generate import BatchGenerator, wired_limit
from mlx_lm.models import (
    afm7,
    granite,
    llama,
    minicpm,
    qwen2,
    qwen3,
    qwen3_5,
    qwen3_next,
)
from mlx_lm.ossia import (
    LoRAConfig,
    PreferencePair,
    TokenizedSequence,
    apply_lora,
    apply_memory_guard,
    build_preference_pairs,
    build_response_mask,
    collate_sequences,
    enable_grad_checkpoint,
    encode_prompt,
    mean_logprobs,
    per_token_logprobs_from_logits,
    precompute_ref_logprobs,
    response_span_from_sequences,
    restore_memory_guard,
    sanitize_model_path,
    save_adapter,
    sequence_logprobs,
    split_backbone_and_head,
)
from mlx_lm.ossia.cli import build_parser
from mlx_lm.tuner.utils import _is_lora_adapter, disable_adapters, load_adapters


def _make_tiny_llama(
    seed: int = 0,
    vocab_size: int = 64,
    hidden_size: int = 32,
    num_layers: int = 2,
    tie_word_embeddings: bool = True,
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
        tie_word_embeddings=tie_word_embeddings,
    )
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


def _perturb_lora_b(model: nn.Module, value: float = 0.25) -> None:
    for _, module in model.named_modules():
        if _is_lora_adapter(module):
            module.lora_b = mx.full(
                module.lora_b.shape, value, dtype=module.lora_b.dtype
            )
    mx.eval(model.trainable_parameters())


class TestOssiaLogprobsAndAdapters(unittest.TestCase):
    def _enable_grad_checkpoint_with_cleanup(self, model: nn.Module) -> None:
        for layer_cls in {type(layer) for layer in model.layers}:
            self.addCleanup(setattr, layer_cls, "__call__", layer_cls.__call__)
        enable_grad_checkpoint(model)

    def test_fast_cross_entropy_matches_fp32_log_softmax_across_dtypes(self):
        mx.random.seed(101)
        targets = mx.random.randint(0, 256, (2, 12), dtype=mx.int32)
        for dtype in (mx.float32, mx.bfloat16, mx.float16):
            with self.subTest(dtype=str(dtype)):
                logits = mx.random.normal((2, 12, 256)).astype(dtype)
                fast_lp = per_token_logprobs_from_logits(logits, targets)

                logits_f32 = logits.astype(mx.float32)
                lsm = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
                ref_lp = mx.take_along_axis(lsm, targets[..., None], axis=-1).squeeze(
                    -1
                )
                mx.eval(fast_lp, ref_lp)

                self.assertEqual(fast_lp.dtype, mx.float32)
                max_diff = float(mx.max(mx.abs(fast_lp - ref_lp)).item())
                tol = (
                    1e-5
                    if (dtype == mx.float32 or mx.default_device() == mx.gpu)
                    else (1e-2 if dtype == mx.float16 else 5e-2)
                )
                self.assertLess(max_diff, tol)

    def test_non_contiguous_slice_logprobs_and_grads_match_reference(self):
        mx.random.seed(1015)
        full_logits = mx.random.normal((2, 8, 64)).astype(mx.float32)
        full_targets = mx.random.randint(0, 64, (2, 8), dtype=mx.int32)

        def fast_loss(x: mx.array) -> mx.array:
            return mx.sum(
                per_token_logprobs_from_logits(x[:, 1:-1, :], full_targets[:, 1:-1])
            )

        def ref_loss(x: mx.array) -> mx.array:
            sliced = x[:, 1:-1, :]
            t_slice = full_targets[:, 1:-1]
            lsm = sliced - mx.logsumexp(sliced, axis=-1, keepdims=True)
            lp = mx.take_along_axis(lsm, t_slice[..., None], axis=-1).squeeze(-1)
            return mx.sum(lp)

        fast_val, fast_grad = mx.value_and_grad(fast_loss)(full_logits)
        ref_val, ref_grad = mx.value_and_grad(ref_loss)(full_logits)
        mx.eval(fast_val, fast_grad, ref_val, ref_grad)

        self.assertTrue(bool(mx.all(mx.isfinite(fast_grad)).item()))
        self.assertAlmostEqual(
            float(fast_val.item()), float(ref_val.item()), delta=1e-4
        )
        self.assertLess(float(mx.max(mx.abs(fast_grad - ref_grad)).item()), 1e-4)

    def test_right_padded_batch_matches_unpadded_single_sequences(self):
        model = _make_tiny_llama(seed=102)
        model.eval()
        seqs = [
            TokenizedSequence(tokens=[1, 5, 9, 12, 14, 2], prompt_len=3),
            TokenizedSequence(tokens=[1, 7, 8, 20, 21, 22, 23, 24, 2], prompt_len=2),
            TokenizedSequence(tokens=[1, 3, 4, 2], prompt_len=2),
        ]

        batched_toks, batched_mask = collate_sequences(seqs, pad_token_id=0)
        _, b_sum, b_cnt = sequence_logprobs(model, batched_toks, batched_mask)
        mx.eval(b_sum, b_cnt)

        for idx, seq in enumerate(seqs):
            s_toks, s_mask = collate_sequences([seq], pad_token_id=0)
            _, s_sum, s_cnt = sequence_logprobs(model, s_toks, s_mask)
            mx.eval(s_sum, s_cnt)
            self.assertEqual(float(b_cnt[idx].item()), float(seq.completion_len))
            self.assertEqual(float(s_cnt[0].item()), float(seq.completion_len))
            self.assertAlmostEqual(
                float(b_sum[idx].item()), float(s_sum[0].item()), delta=1e-4
            )

    def test_empty_completion_mean_logprobs_has_no_nan(self):
        sum_lp = mx.array([0.0, -4.0], dtype=mx.float32)
        counts = mx.array([0.0, 2.0], dtype=mx.float32)
        out = mean_logprobs(sum_lp, counts)
        mx.eval(out)
        self.assertEqual(out.tolist(), [0.0, -2.0])

    def test_precompute_ref_logprobs_with_disable_adapters_and_grad_checkpoint(
        self,
    ):
        model = _make_tiny_llama(seed=103)
        pairs = [
            PreferencePair(
                chosen=TokenizedSequence(tokens=[1, 4, 5, 10, 11, 2], prompt_len=3),
                rejected=TokenizedSequence(
                    tokens=[1, 4, 5, 20, 21, 22, 2], prompt_len=3
                ),
            ),
            PreferencePair(
                chosen=TokenizedSequence(tokens=[1, 8, 9, 15, 2], prompt_len=3),
                rejected=TokenizedSequence(tokens=[1, 8, 9, 30, 31, 2], prompt_len=3),
            ),
        ]

        base_refs = precompute_ref_logprobs(
            model, pairs, batch_size=1, disable_lora=False
        )

        apply_lora(model, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1))
        _perturb_lora_b(model, 0.25)
        self._enable_grad_checkpoint_with_cleanup(model)

        # Native disable_adapters + grad_checkpoint matches base model exactly.
        disabled_refs = precompute_ref_logprobs(
            model, pairs, batch_size=2, disable_lora=True
        )
        for (bc, br), (dc, dr) in zip(base_refs, disabled_refs):
            self.assertAlmostEqual(bc, dc, delta=1e-4)
            self.assertAlmostEqual(br, dr, delta=1e-4)

        # disable_lora=False uses the active adapter as pi_ref.
        adapted_refs = precompute_ref_logprobs(
            model, pairs, batch_size=2, disable_lora=False
        )
        self.assertGreater(abs(adapted_refs[0][0] - base_refs[0][0]), 1e-2)

        # Direct disable_adapters check with grad_checkpoint active.
        x = mx.array([[1, 4, 5, 10, 11]], dtype=mx.int32)
        with disable_adapters(model):
            out = model(x)
            mx.eval(out)
        fresh_base = _make_tiny_llama(seed=103)
        ref_out = fresh_base(x)
        mx.eval(ref_out)
        self.assertTrue(mx.array_equal(out, ref_out))

    def test_save_adapter_and_load_adapters_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            model = _make_tiny_llama(seed=104)
            lora_cfg = LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)
            apply_lora(model, lora_cfg)
            _perturb_lora_b(model, 0.2)

            x = mx.array([[1, 8, 12, 20, 4]], dtype=mx.int32)
            expected_logits = model(x)
            mx.eval(expected_logits)

            adapter_dir = save_adapter(
                model,
                tmp_path / "saved_adapter",
                lora_cfg,
                extra_config={"trainer": "unit_test"},
            )
            self.assertTrue((adapter_dir / "adapters.safetensors").exists())
            self.assertTrue((adapter_dir / "adapter_config.json").exists())

            cfg_json = json.loads((adapter_dir / "adapter_config.json").read_text())
            self.assertEqual(cfg_json["fine_tune_type"], "lora")
            self.assertEqual(cfg_json["num_layers"], -1)
            self.assertEqual(
                cfg_json["lora_parameters"],
                {"rank": 4, "scale": 2.0, "dropout": 0.0},
            )

            fresh_base = _make_tiny_llama(seed=104)
            reloaded = load_adapters(fresh_base, str(adapter_dir))
            reloaded.eval()
            reloaded_logits = reloaded(x)
            mx.eval(reloaded_logits)

            max_diff = float(mx.max(mx.abs(reloaded_logits - expected_logits)).item())
            self.assertLess(max_diff, 1e-5)

            # 4-bit QLoRA adapter reloads cleanly onto full-precision base.
            q_model = _make_tiny_llama(seed=105, hidden_size=64)
            nn.quantize(q_model, group_size=32, bits=4)
            mx.eval(q_model.parameters())
            apply_lora(q_model, lora_cfg)
            _perturb_lora_b(q_model, 0.15)
            q_dir = save_adapter(q_model, tmp_path / "qlora_adapter", lora_cfg)

            fp_base = _make_tiny_llama(seed=105, hidden_size=64)
            q_reloaded = load_adapters(fp_base, str(q_dir))
            out = q_reloaded(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
            mx.eval(out)
            self.assertTrue(bool(mx.all(mx.isfinite(out)).item()))

    def test_encode_prompt_no_double_bos_and_preference_pairs(self):
        class StrTemplateTokenizer:
            chat_template = "dummy"
            bos_token_id = 1
            eos_token_id = 2

            def apply_chat_template(self, messages, add_generation_prompt=True):
                return "<bos>" + "|".join(m["content"] for m in messages)

            def encode(self, text, add_special_tokens=True):
                toks = [1 if text.startswith("<bos>") else 9, 10, 11]
                return ([self.bos_token_id] + toks) if add_special_tokens else toks

        tok = StrTemplateTokenizer()
        ids = encode_prompt(tok, "hello")
        self.assertEqual(ids.count(1), 1)

        pairs = build_preference_pairs(
            [{"prompt": "q", "chosen": "yes", "rejected": "no"}],
            tok,
            max_seq_len=6,
        )
        self.assertEqual(len(pairs), 1)
        self.assertLessEqual(pairs[0].chosen.total_len, 6)
        self.assertGreaterEqual(pairs[0].chosen.completion_len, 1)

    def test_afm7_fused_lora_save_adapter_and_load_adapters_roundtrip(self):
        args = afm7.ModelArgs(
            model_type="afm7",
            vocab_size=32,
            hidden_dim=32,
            num_layers=1,
            num_kv_reuse_layers=0,
            num_heads=4,
            num_kv_heads=2,
        )
        mx.random.seed(111)
        model = afm7.Model(args)
        mx.eval(model.parameters())

        lora_cfg = LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1)
        apply_lora(model, lora_cfg)
        for _, module in model.named_modules():
            if _is_lora_adapter(module):
                if isinstance(module.lora_b, list):
                    module.lora_b = [
                        mx.full(b.shape, 0.15, dtype=b.dtype) for b in module.lora_b
                    ]
                else:
                    module.lora_b = mx.full(
                        module.lora_b.shape, 0.15, dtype=module.lora_b.dtype
                    )
        mx.eval(model.trainable_parameters())

        trainable = dict(tree_flatten(model.trainable_parameters()))
        self.assertEqual(len(trainable), 14)

        x = mx.array([[1, 5, 9, 12]], dtype=mx.int32)
        expected_logits = model(x)
        mx.eval(expected_logits)

        with tempfile.TemporaryDirectory() as tmpdir:
            adapter_dir = save_adapter(model, Path(tmpdir) / "afm7_adapter", lora_cfg)
            saved_weights = mx.load(str(adapter_dir / "adapters.safetensors"))
            self.assertEqual(set(saved_weights.keys()), set(trainable.keys()))
            self.assertEqual(len(saved_weights), 14)
            fused_qkv_keys = [k for k in saved_weights if "qkv_proj.lora_" in k]
            self.assertEqual(len(fused_qkv_keys), 6)

            mx.random.seed(111)
            fresh_base = afm7.Model(args)
            mx.eval(fresh_base.parameters())
            reloaded = load_adapters(fresh_base, str(adapter_dir))
            reloaded.eval()
            reloaded_logits = reloaded(x)
            mx.eval(reloaded_logits)

            max_diff = float(mx.max(mx.abs(reloaded_logits - expected_logits)).item())
            self.assertLess(max_diff, 1e-5)

    def test_preference_pair_truncation_shares_exact_prompt_prefix(self):
        class CharTokenizer:
            eos_token_id = 2
            eos_token_ids = {2}
            bos_token_id = 1
            chat_template = None

            def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
                ids = [3 + (ord(ch) % 28) for ch in text]
                return ([self.bos_token_id] + ids) if add_special_tokens else ids

        tok = CharTokenizer()
        pairs = build_preference_pairs(
            [{"prompt": "abcdef", "chosen": "x", "rejected": "abcd"}],
            tok,
            max_seq_len=6,
        )
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair.chosen.prompt_len, pair.rejected.prompt_len)
        self.assertEqual(
            pair.chosen.tokens[: pair.chosen.prompt_len],
            pair.rejected.tokens[: pair.rejected.prompt_len],
        )
        self.assertLessEqual(pair.chosen.total_len, 6)
        self.assertLessEqual(pair.rejected.total_len, 6)
        self.assertGreaterEqual(pair.chosen.completion_len, 1)
        self.assertGreaterEqual(pair.rejected.completion_len, 1)

    def test_save_adapter_sanitizes_local_model_path_and_preserves_hf_repo_id(
        self,
    ):
        self.assertEqual(
            sanitize_model_path("/tmp/private_dir/Llama-3.2-1B-Instruct"),
            "Llama-3.2-1B-Instruct",
        )
        self.assertEqual(
            sanitize_model_path("~/local_models/Qwen3-4B"),
            "Qwen3-4B",
        )
        self.assertEqual(
            sanitize_model_path("meta-llama/Llama-3.2-1B-Instruct"),
            "meta-llama/Llama-3.2-1B-Instruct",
        )

        model = _make_tiny_llama(seed=112)
        lora_cfg = LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1)
        apply_lora(model, lora_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            local_dir = save_adapter(
                model,
                tmp_path / "local_adapter",
                lora_cfg,
                extra_config={
                    "trainer": "dpo",
                    "model_path": "/tmp/private_workspace/Llama-3.2-1B-Instruct",
                },
            )
            local_cfg = json.loads((local_dir / "adapter_config.json").read_text())
            self.assertEqual(local_cfg["model_path"], "Llama-3.2-1B-Instruct")
            self.assertNotIn("private_workspace", local_cfg["model_path"])

            hf_dir = save_adapter(
                model,
                tmp_path / "hf_adapter",
                lora_cfg,
                extra_config={
                    "trainer": "dpo",
                    "model_path": "meta-llama/Llama-3.2-1B-Instruct",
                },
            )
            hf_cfg = json.loads((hf_dir / "adapter_config.json").read_text())
            self.assertEqual(hf_cfg["model_path"], "meta-llama/Llama-3.2-1B-Instruct")

    def test_response_span_vocab_projection_matches_full_logits_and_grads(self):
        seqs = [
            TokenizedSequence(tokens=[1, 4, 5, 6, 7, 8, 9, 10, 11, 2], prompt_len=7),
            TokenizedSequence(tokens=[1, 3, 4, 5, 6, 7, 12, 13, 2], prompt_len=6),
        ]
        toks, mask = collate_sequences(seqs, pad_token_id=0)
        span = response_span_from_sequences(seqs)
        self.assertEqual(span, (5, 9))

        # 1. Untied lm_head and tied embed_tokens.as_linear
        for tied in (False, True):
            with self.subTest(tied=tied):
                mx.random.seed(120 + int(tied))
                args = llama.ModelArgs(
                    model_type="llama",
                    hidden_size=32,
                    num_hidden_layers=2,
                    intermediate_size=64,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    rms_norm_eps=1e-5,
                    vocab_size=64,
                    tie_word_embeddings=tied,
                )
                model = llama.Model(args)
                apply_lora(
                    model, LoRAConfig(rank=4, scale=2.0, dropout=0.0, num_layers=-1)
                )
                _perturb_lora_b(model, 0.1)

                split = split_backbone_and_head(model)
                self.assertIsNotNone(split)

                full_lp, full_sum, full_cnt = sequence_logprobs(model, toks, mask)
                span_lp, span_sum, span_cnt = sequence_logprobs(
                    model, toks, mask, response_span=span
                )
                mx.eval(full_lp, full_sum, full_cnt, span_lp, span_sum, span_cnt)

                self.assertEqual(span_lp.shape, full_lp.shape)
                self.assertTrue(mx.allclose(span_lp, full_lp, atol=1e-5))
                self.assertTrue(mx.allclose(span_sum, full_sum, atol=1e-5))
                self.assertTrue(mx.array_equal(span_cnt, full_cnt))

                # Gradient parity on trainable LoRA weights
                _, full_grads = nn.value_and_grad(
                    model, lambda m: mx.sum(sequence_logprobs(m, toks, mask)[1])
                )(model)
                _, span_grads = nn.value_and_grad(
                    model,
                    lambda m: mx.sum(
                        sequence_logprobs(m, toks, mask, response_span=span)[1]
                    ),
                )(model)
                mx.eval(full_grads, span_grads)
                for (k1, g1), (k2, g2) in zip(
                    tree_flatten(full_grads), tree_flatten(span_grads)
                ):
                    self.assertEqual(k1, k2)
                    self.assertLess(float(mx.max(mx.abs(g1 - g2)).item()), 1e-4, k1)

                # Verify head only receives the sliced response span width (4, not 9)
                seen_shapes: list[tuple[int, ...]] = []
                if not tied:
                    orig_head = model.lm_head

                    def recording_head(h):
                        seen_shapes.append(tuple(h.shape))
                        return orig_head(h)

                    with patch.object(model, "lm_head", side_effect=recording_head):
                        out_lp, _, _ = sequence_logprobs(
                            model, toks, mask, response_span=span
                        )
                        mx.eval(out_lp)
                    self.assertEqual(seen_shapes, [(2, span[1] - span[0], 32)])

        # 2. Additional allowlisted models: qwen2, qwen3, qwen3_5, qwen3_next, afm7
        mx.random.seed(122)
        q2 = qwen2.Model(
            qwen2.ModelArgs(
                model_type="qwen2",
                hidden_size=32,
                num_hidden_layers=1,
                intermediate_size=64,
                num_attention_heads=4,
                rms_norm_eps=1e-5,
                vocab_size=64,
                num_key_value_heads=2,
                tie_word_embeddings=True,
            )
        )
        mx.eval(q2.parameters())
        self.assertIsNotNone(split_backbone_and_head(q2))
        q2_full = sequence_logprobs(q2, toks, mask)[1]
        q2_span = sequence_logprobs(q2, toks, mask, response_span=span)[1]
        mx.eval(q2_full, q2_span)
        self.assertTrue(mx.allclose(q2_full, q2_span, atol=1e-5))

        mx.random.seed(123)
        q3 = qwen3.Model(
            qwen3.ModelArgs(
                model_type="qwen3",
                hidden_size=32,
                num_hidden_layers=1,
                intermediate_size=64,
                num_attention_heads=4,
                rms_norm_eps=1e-5,
                vocab_size=64,
                num_key_value_heads=2,
                max_position_embeddings=64,
                head_dim=8,
                tie_word_embeddings=True,
                rope_theta=10000.0,
            )
        )
        mx.eval(q3.parameters())
        self.assertIsNotNone(split_backbone_and_head(q3))
        q3_full = sequence_logprobs(q3, toks, mask)[1]
        q3_span = sequence_logprobs(q3, toks, mask, response_span=span)[1]
        mx.eval(q3_full, q3_span)
        self.assertTrue(mx.allclose(q3_full, q3_span, atol=1e-5))

        mx.random.seed(124)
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
        mx.eval(q35.parameters())
        self.assertIsNotNone(split_backbone_and_head(q35))
        q35_full = sequence_logprobs(q35, toks, mask)[1]
        q35_span = sequence_logprobs(q35, toks, mask, response_span=span)[1]
        mx.eval(q35_full, q35_span)
        self.assertTrue(mx.allclose(q35_full, q35_span, atol=1e-4))
        # Sharded qwen3_5 must fall back to full forward (returns None).
        q35.sharding_group = object()
        self.assertIsNone(split_backbone_and_head(q35))

        mx.random.seed(1245)
        q3n = qwen3_next.Model(
            qwen3_next.ModelArgs(
                model_type="qwen3_next",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=4,
                linear_num_value_heads=4,
                linear_num_key_heads=2,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_conv_kernel_dim=4,
                num_experts=2,
                num_experts_per_tok=1,
                decoder_sparse_step=1,
                shared_expert_intermediate_size=32,
                mlp_only_layers=[0, 1],
                moe_intermediate_size=32,
                rms_norm_eps=1e-5,
                vocab_size=64,
                num_key_value_heads=2,
                rope_theta=10000.0,
                partial_rotary_factor=0.5,
                max_position_embeddings=64,
                head_dim=8,
                tie_word_embeddings=False,
                full_attention_interval=2,
            )
        )
        mx.eval(q3n.parameters())
        self.assertIsNotNone(split_backbone_and_head(q3n))
        q3n_full = sequence_logprobs(q3n, toks, mask)[1]
        q3n_span = sequence_logprobs(q3n, toks, mask, response_span=span)[1]
        mx.eval(q3n_full, q3n_span)
        self.assertTrue(mx.allclose(q3n_full, q3n_span, atol=1e-4))

        mx.random.seed(125)
        afm = afm7.Model(
            afm7.ModelArgs(
                model_type="afm7",
                vocab_size=64,
                hidden_dim=32,
                num_layers=1,
                num_kv_reuse_layers=0,
                num_heads=4,
                num_kv_heads=2,
            )
        )
        mx.eval(afm.parameters())
        self.assertIsNotNone(split_backbone_and_head(afm))
        afm_full = sequence_logprobs(afm, toks, mask)[1]
        afm_span = sequence_logprobs(afm, toks, mask, response_span=span)[1]
        mx.eval(afm_full, afm_span)
        self.assertTrue(mx.allclose(afm_full, afm_span, atol=1e-5))

        # 3. Real non-allowlisted models with post/pre-head transforms MUST fall back
        # and match exact logits, counts, and LoRA gradients.
        mx.random.seed(126)
        gran = granite.Model(
            granite.ModelArgs(
                model_type="granite",
                hidden_size=32,
                num_hidden_layers=1,
                intermediate_size=64,
                num_attention_heads=4,
                rms_norm_eps=1e-5,
                vocab_size=64,
                logits_scaling=2.5,
                attention_multiplier=0.25,
                embedding_multiplier=1.5,
                residual_multiplier=0.5,
                max_position_embeddings=64,
                num_key_value_heads=2,
                attention_bias=False,
                mlp_bias=False,
                rope_theta=10000.0,
                tie_word_embeddings=True,
            )
        )
        mx.eval(gran.parameters())
        apply_lora(gran, LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1))
        _perturb_lora_b(gran, 0.1)
        self.assertIsNone(split_backbone_and_head(gran))
        g_full_lp, g_full_sum, g_full_cnt = sequence_logprobs(gran, toks, mask)
        g_span_lp, g_span_sum, g_span_cnt = sequence_logprobs(
            gran, toks, mask, response_span=span
        )
        mx.eval(g_full_lp, g_full_sum, g_full_cnt, g_span_lp, g_span_sum, g_span_cnt)
        self.assertTrue(mx.allclose(g_full_lp, g_span_lp, atol=1e-6))
        self.assertTrue(mx.allclose(g_full_sum, g_span_sum, atol=1e-6))
        self.assertTrue(mx.array_equal(g_full_cnt, g_span_cnt))
        _, g_full_grads = nn.value_and_grad(
            gran, lambda m: mx.sum(sequence_logprobs(m, toks, mask)[1])
        )(gran)
        _, g_span_grads = nn.value_and_grad(
            gran,
            lambda m: mx.sum(sequence_logprobs(m, toks, mask, response_span=span)[1]),
        )(gran)
        mx.eval(g_full_grads, g_span_grads)
        for (k1, v1), (k2, v2) in zip(
            tree_flatten(g_full_grads), tree_flatten(g_span_grads)
        ):
            self.assertEqual(k1, k2)
            self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-6, k1)

        mx.random.seed(127)
        mcpm = minicpm.Model(
            minicpm.ModelArgs(
                model_type="minicpm",
                hidden_size=32,
                dim_model_base=16,
                num_hidden_layers=1,
                intermediate_size=64,
                num_attention_heads=4,
                rms_norm_eps=1e-5,
                vocab_size=64,
                num_key_value_heads=2,
                scale_depth=1.4,
                scale_emb=1.2,
                tie_word_embeddings=False,
            )
        )
        mx.eval(mcpm.parameters())
        self.assertIsNone(split_backbone_and_head(mcpm))
        m_full = sequence_logprobs(mcpm, toks, mask)[1]
        m_span = sequence_logprobs(mcpm, toks, mask, response_span=span)[1]
        mx.eval(m_full, m_span)
        self.assertTrue(mx.allclose(m_full, m_span, atol=1e-6))

        # 4. Arbitrary nested wrappers, llama subclasses, and masked dummy-vocab
        # heads MUST fall back safely (and never produce 0 * -inf = NaN!).
        class NestedBackboneWrapper(nn.Module):
            def __init__(self, inner_lm):
                super().__init__()
                self.language_model = inner_lm

        class NestedTextModel(nn.Module):
            def __init__(self, base_llama):
                super().__init__()
                self.args = base_llama.args
                self.model = NestedBackboneWrapper(base_llama.model)
                self.lm_head = base_llama.lm_head

            def __call__(self, inputs):
                return self.lm_head(self.model.language_model(inputs)) * 0.5

        nested = NestedTextModel(_make_tiny_llama(seed=128, tie_word_embeddings=False))
        self.assertIsNone(split_backbone_and_head(nested))
        n_full = sequence_logprobs(nested, toks, mask)[1]
        n_span = sequence_logprobs(nested, toks, mask, response_span=span)[1]
        mx.eval(n_full, n_span)
        self.assertTrue(mx.allclose(n_full, n_span, atol=1e-6))

        class LlamaSubclassWithScaling(llama.Model):
            def __call__(self, inputs, cache=None, input_embeddings=None):
                return super().__call__(inputs, cache, input_embeddings) * 0.5

        sub_args = llama.ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=1,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=64,
            tie_word_embeddings=False,
        )
        mx.random.seed(129)
        sub_llama = LlamaSubclassWithScaling(sub_args)
        mx.eval(sub_llama.parameters())
        self.assertIsNone(split_backbone_and_head(sub_llama))
        sl_full = sequence_logprobs(sub_llama, toks, mask)[1]
        sl_span = sequence_logprobs(sub_llama, toks, mask, response_span=span)[1]
        mx.eval(sl_full, sl_span)
        self.assertTrue(mx.allclose(sl_full, sl_span, atol=1e-6))

        class DummyVocabMaskedModel(nn.Module):
            """Mimics phi3small dummy-vocab masking (-inf on masked tail)."""

            def __init__(self, base_llama):
                super().__init__()
                self.args = base_llama.args
                self.model = base_llama.model
                self.lm_head = base_llama.lm_head

            def __call__(self, inputs):
                logits = self.lm_head(self.model(inputs)) / 2.0
                # Mask vocab IDs >= 50 to -inf (dummy tail).
                vocab_idx = mx.arange(logits.shape[-1])
                return mx.where(vocab_idx >= 50, -mx.inf, logits)

        masked_base = _make_tiny_llama(seed=130, tie_word_embeddings=False)
        apply_lora(
            masked_base, LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1)
        )
        _perturb_lora_b(masked_base, 0.1)
        masked_model = DummyVocabMaskedModel(masked_base)
        self.assertIsNone(split_backbone_and_head(masked_model))
        # Include a dummy vocab token (>50) at a masked-out prompt/pad position!
        seqs_with_dummy = [
            TokenizedSequence(tokens=[1, 55, 5, 10, 11, 2], prompt_len=3),
            TokenizedSequence(tokens=[1, 4, 5, 12, 2], prompt_len=3),
        ]
        d_toks, d_mask = collate_sequences(seqs_with_dummy, pad_token_id=58)
        d_span = response_span_from_sequences(seqs_with_dummy)
        d_lp_full, d_sum_full, _ = sequence_logprobs(masked_model, d_toks, d_mask)
        d_lp_span, d_sum_span, _ = sequence_logprobs(
            masked_model, d_toks, d_mask, response_span=d_span
        )
        mx.eval(d_lp_full, d_sum_full, d_lp_span, d_sum_span)
        self.assertTrue(bool(mx.all(mx.isfinite(d_lp_full)).item()))
        self.assertTrue(bool(mx.all(mx.isfinite(d_sum_full)).item()))
        self.assertTrue(mx.allclose(d_lp_full, d_lp_span, atol=1e-6))
        self.assertTrue(mx.allclose(d_sum_full, d_sum_span, atol=1e-6))
        _, dm_full_g = nn.value_and_grad(
            masked_model, lambda m: mx.sum(sequence_logprobs(m, d_toks, d_mask)[1])
        )(masked_model)
        _, dm_span_g = nn.value_and_grad(
            masked_model,
            lambda m: mx.sum(
                sequence_logprobs(m, d_toks, d_mask, response_span=d_span)[1]
            ),
        )(masked_model)
        mx.eval(dm_full_g, dm_span_g)
        for (k1, v1), (k2, v2) in zip(tree_flatten(dm_full_g), tree_flatten(dm_span_g)):
            self.assertEqual(k1, k2)
            self.assertTrue(bool(mx.all(mx.isfinite(v1)).item()), k1)
            self.assertTrue(bool(mx.all(mx.isfinite(v2)).item()), k1)
            self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-6, k1)

        # Low-ID masked vocab (including token 0!) with token 0 in prompt & padding:
        # inactive positions must NEVER trigger NaN gradients on Metal or CPU.
        class LowIdVocabMaskedModel(nn.Module):
            def __init__(self, base_llama):
                super().__init__()
                self.args = base_llama.args
                self.model = base_llama.model
                self.lm_head = base_llama.lm_head

            def __call__(self, inputs):
                logits = self.lm_head(self.model(inputs))
                vocab_idx = mx.arange(logits.shape[-1])
                return mx.where(vocab_idx < 10, -mx.inf, logits)

        low_base = _make_tiny_llama(seed=1305, tie_word_embeddings=False)
        apply_lora(low_base, LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1))
        _perturb_lora_b(low_base, 0.1)
        low_masked = LowIdVocabMaskedModel(low_base)
        self.assertIsNone(split_backbone_and_head(low_masked))
        low_seqs = [
            TokenizedSequence(tokens=[0, 3, 5, 12, 15, 20], prompt_len=3),
            TokenizedSequence(tokens=[0, 2, 4, 18, 22], prompt_len=3),
        ]
        l_toks, l_mask = collate_sequences(low_seqs, pad_token_id=0)
        l_span = response_span_from_sequences(low_seqs)
        l_lp_full, l_sum_full, _ = sequence_logprobs(low_masked, l_toks, l_mask)
        l_lp_span, l_sum_span, _ = sequence_logprobs(
            low_masked, l_toks, l_mask, response_span=l_span
        )
        mx.eval(l_lp_full, l_sum_full, l_lp_span, l_sum_span)
        self.assertTrue(bool(mx.all(mx.isfinite(l_lp_full)).item()))
        self.assertTrue(bool(mx.all(mx.isfinite(l_sum_full)).item()))
        self.assertTrue(mx.allclose(l_lp_full, l_lp_span, atol=1e-6))
        self.assertTrue(mx.allclose(l_sum_full, l_sum_span, atol=1e-6))
        _, lm_full_g = nn.value_and_grad(
            low_masked, lambda m: mx.sum(sequence_logprobs(m, l_toks, l_mask)[1])
        )(low_masked)
        _, lm_span_g = nn.value_and_grad(
            low_masked,
            lambda m: mx.sum(
                sequence_logprobs(m, l_toks, l_mask, response_span=l_span)[1]
            ),
        )(low_masked)
        mx.eval(lm_full_g, lm_span_g)
        for (k1, v1), (k2, v2) in zip(tree_flatten(lm_full_g), tree_flatten(lm_span_g)):
            self.assertEqual(k1, k2)
            self.assertTrue(bool(mx.all(mx.isfinite(v1)).item()), k1)
            self.assertTrue(bool(mx.all(mx.isfinite(v2)).item()), k1)
            self.assertLess(float(mx.max(mx.abs(v1 - v2)).item()), 1e-6, k1)

        # B1 exact class identity: dynamically spoofed class matching module/qualname
        # strings MUST NOT match the allowlist!
        class SpoofLlama(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.args = inner.args
                self.model = inner.model
                self.lm_head = inner.lm_head

            def __call__(self, inputs):
                return self.lm_head(self.model(inputs)) * 0.25

        SpoofLlama.__module__ = "mlx_lm.models.llama.model"
        SpoofLlama.__qualname__ = "Model"
        spoof = SpoofLlama(_make_tiny_llama(seed=132, tie_word_embeddings=False))
        self.assertIsNone(split_backbone_and_head(spoof))
        sp_full = sequence_logprobs(spoof, toks, mask)[1]
        sp_span = sequence_logprobs(spoof, toks, mask, response_span=span)[1]
        mx.eval(sp_full, sp_span)
        self.assertTrue(mx.allclose(sp_full, sp_span, atol=1e-6))

        # Empty-completion row does not widen response_span; invalid inputs raise.
        empty_and_real = [
            TokenizedSequence(tokens=[1, 2, 3, 4], prompt_len=4),
            TokenizedSequence(tokens=[1, 4, 5, 6, 7, 8, 9], prompt_len=5),
        ]
        self.assertEqual(response_span_from_sequences(empty_and_real), (4, 6))
        with self.assertRaises(ValueError):
            build_response_mask(total_len=4, prompt_len=-1)
        with self.assertRaises(ValueError):
            sequence_logprobs(masked_model, mx.array([[1]], dtype=mx.int32), d_mask)

        # Empty response_span returns exact zeros without failing.
        z_lp, z_sum, z_cnt = sequence_logprobs(
            masked_model, toks, mask, response_span=(5, 5)
        )
        mx.eval(z_lp, z_sum, z_cnt)
        self.assertEqual(z_lp.shape, mask.shape)
        self.assertEqual(float(mx.abs(z_sum).max().item()), 0.0)
        self.assertEqual(float(mx.abs(z_cnt).max().item()), 0.0)

    def test_all_zero_mask_and_position_varying_masked_vocab_grads_stay_finite(self):
        # H1a: All-zero mask on LowIdVocabMaskedModel (ID 0-9 = -inf) MUST produce
        # exact zero logprobs/counts and finite zero gradients on BOTH response_span=None
        # and explicit non-empty response_span=(0, 2).
        class LowIdMasked(nn.Module):
            def __init__(self, base_llama: llama.Model):
                super().__init__()
                self.args = base_llama.args
                self.model = base_llama.model
                self.lm_head = base_llama.lm_head

            def __call__(self, inputs: mx.array) -> mx.array:
                logits = self.lm_head(self.model(inputs))
                vocab_idx = mx.arange(logits.shape[-1])
                return mx.where(vocab_idx < 10, -mx.inf, logits)

        low_base = _make_tiny_llama(seed=135, tie_word_embeddings=False)
        apply_lora(low_base, LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1))
        _perturb_lora_b(low_base, 0.1)
        low_model = LowIdMasked(low_base)

        z_toks = mx.array([[12, 15, 20]], dtype=mx.int32)
        z_mask = mx.array([[0.0, 0.0]], dtype=mx.float32)

        for rspan in (None, (0, 2)):
            with self.subTest(case="all_zero_mask", response_span=rspan):
                lp, s_lp, cnt = sequence_logprobs(
                    low_model, z_toks, z_mask, response_span=rspan
                )
                mx.eval(lp, s_lp, cnt)
                self.assertEqual(lp.tolist(), [[0.0, 0.0]])
                self.assertEqual(s_lp.tolist(), [0.0])
                self.assertEqual(cnt.tolist(), [0.0])

                _, grads = nn.value_and_grad(
                    low_model,
                    lambda m, sp=rspan: mx.sum(
                        sequence_logprobs(m, z_toks, z_mask, response_span=sp)[1]
                    ),
                )(low_model)
                mx.eval(grads)
                for k, g in tree_flatten(grads):
                    self.assertTrue(bool(mx.all(mx.isfinite(g)).item()), k)
                    self.assertEqual(float(mx.max(mx.abs(g)).item()), 0.0, k)

        # H1b: Position-varying vocabulary masks (even positions mask IDs < 32 to -inf;
        # odd positions mask IDs >= 32 to -inf) with forbidden inactive targets on BOTH
        # even and odd positions MUST stay finite and match between full and span paths.
        class PositionVaryingMaskedModel(nn.Module):
            def __init__(self, base_llama: llama.Model):
                super().__init__()
                self.args = base_llama.args
                self.model = base_llama.model
                self.lm_head = base_llama.lm_head

            def __call__(self, inputs: mx.array) -> mx.array:
                logits = self.lm_head(self.model(inputs))
                seq_pos = mx.arange(logits.shape[1])[None, :, None]
                vocab_idx = mx.arange(logits.shape[-1])[None, None, :]
                even_pos = (seq_pos % 2) == 0
                forbidden = mx.where(even_pos, vocab_idx < 32, vocab_idx >= 32)
                return mx.where(forbidden, -mx.inf, logits)

        pv_base = _make_tiny_llama(seed=136, tie_word_embeddings=False)
        apply_lora(pv_base, LoRAConfig(rank=2, scale=2.0, dropout=0.0, num_layers=-1))
        _perturb_lora_b(pv_base, 0.1)
        pv_model = PositionVaryingMaskedModel(pv_base)
        self.assertIsNone(split_backbone_and_head(pv_model))

        # Target positions 0..4:
        #   pos 0 (even, inactive): forbidden id 5 (<32)
        #   pos 1 (odd,  inactive): forbidden id 50 (>=32)
        #   pos 2 (even, active):   valid id 40 (>=32)
        #   pos 3 (odd,  active):   valid id 12 (<32)
        #   pos 4 (even, row 0 active id 45; row 1 inactive pad id 0 [<32 forbidden!])
        pv_seqs = [
            TokenizedSequence(tokens=[1, 5, 50, 40, 12, 45], prompt_len=3),
            TokenizedSequence(tokens=[1, 3, 55, 41, 14], prompt_len=3),
        ]
        pv_toks, pv_mask = collate_sequences(pv_seqs, pad_token_id=0)
        pv_span = response_span_from_sequences(pv_seqs)
        self.assertEqual(pv_span, (2, 5))

        pv_lp_full, pv_sum_full, pv_cnt_full = sequence_logprobs(
            pv_model, pv_toks, pv_mask
        )
        pv_lp_span, pv_sum_span, pv_cnt_span = sequence_logprobs(
            pv_model, pv_toks, pv_mask, response_span=pv_span
        )
        mx.eval(
            pv_lp_full,
            pv_sum_full,
            pv_cnt_full,
            pv_lp_span,
            pv_sum_span,
            pv_cnt_span,
        )
        self.assertTrue(bool(mx.all(mx.isfinite(pv_lp_full)).item()))
        self.assertTrue(bool(mx.all(mx.isfinite(pv_sum_full)).item()))
        self.assertTrue(mx.allclose(pv_lp_full, pv_lp_span, atol=1e-6))
        self.assertTrue(mx.allclose(pv_sum_full, pv_sum_span, atol=1e-6))
        self.assertTrue(mx.array_equal(pv_cnt_full, pv_cnt_span))

        _, pv_full_g = nn.value_and_grad(
            pv_model, lambda m: mx.sum(sequence_logprobs(m, pv_toks, pv_mask)[1])
        )(pv_model)
        _, pv_span_g = nn.value_and_grad(
            pv_model,
            lambda m: mx.sum(
                sequence_logprobs(m, pv_toks, pv_mask, response_span=pv_span)[1]
            ),
        )(pv_model)
        mx.eval(pv_full_g, pv_span_g)
        for (k1, g1), (k2, g2) in zip(tree_flatten(pv_full_g), tree_flatten(pv_span_g)):
            self.assertEqual(k1, k2)
            self.assertTrue(bool(mx.all(mx.isfinite(g1)).item()), k1)
            self.assertTrue(bool(mx.all(mx.isfinite(g2)).item()), k1)
            self.assertLess(float(mx.max(mx.abs(g1 - g2)).item()), 1e-6, k1)

        # Empty batch (B=0, T=3) raises ValueError explicitly.
        with self.assertRaises(ValueError):
            sequence_logprobs(
                low_model,
                mx.zeros((0, 3), dtype=mx.int32),
                mx.zeros((0, 2), dtype=mx.float32),
            )

    def test_apply_memory_guard_and_cli_flag(self):
        # Argument validation occurs BEFORE any global mutation (C11).
        with (
            patch.object(mx, "set_cache_limit") as mock_cache,
            patch.object(mx, "set_wired_limit") as mock_wired,
        ):
            for kwargs in (
                {"cache_limit_gb": -1.0},
                {"cache_limit_gb": float("nan")},
                {"cache_limit_gb": float("inf")},
                {"cache_limit_gb": True},
                {"cache_limit_gb": 1.0, "wired_limit_mb": -1},
                {"cache_limit_gb": 1.0, "wired_limit_mb": float("nan")},
                {"cache_limit_gb": 1.0, "wired_limit_mb": False},
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        apply_memory_guard(**kwargs)
            mock_cache.assert_not_called()
            mock_wired.assert_not_called()

        # Partial failure rolls back cache limit and preserve flag cleanly.
        with (
            patch.object(mx, "default_device", return_value=mx.gpu),
            patch.object(mx.metal, "is_available", return_value=True),
            patch.object(mx, "set_cache_limit", return_value=9999) as mock_cache,
            patch.object(
                mx, "set_wired_limit", side_effect=RuntimeError("wired failed")
            ),
        ):
            prev_flag = mlx_utils._PRESERVE_WIRED_LIMIT
            try:
                with self.assertRaises(RuntimeError):
                    apply_memory_guard(cache_limit_gb=0.5, wired_limit_mb=0)
                self.assertEqual(mock_cache.call_count, 2)
                self.assertEqual(mock_cache.call_args_list[0].args, (500_000_000,))
                self.assertEqual(mock_cache.call_args_list[1].args, (9999,))
                self.assertEqual(mlx_utils._PRESERVE_WIRED_LIMIT, prev_flag)
            finally:
                mlx_utils._PRESERVE_WIRED_LIMIT = prev_flag

        # Real CPU execution: does not enable _PRESERVE_WIRED_LIMIT when Metal wiring did not run.
        prev_preserve_cpu = mlx_utils._PRESERVE_WIRED_LIMIT
        info = apply_memory_guard(cache_limit_gb=0.5, wired_limit_mb=0)
        try:
            self.assertEqual(info["cache_limit_bytes"], 500_000_000)
            self.assertEqual(info["wired_limit_mb"], 0)
            self.assertTrue(info["cache_limit_applied"])
            if mx.default_device() == mx.cpu:
                self.assertFalse(info["wired_limit_applied"])
                self.assertFalse(info["preserve_wired_limit_applied"])
                self.assertNotIn("wired_limit_bytes", info)
                self.assertEqual(mlx_utils._PRESERVE_WIRED_LIMIT, prev_preserve_cpu)
        finally:
            restore_memory_guard(info)

        # Mocked GPU path: verify wired_limit=0 is preserved across
        # maybe_set_recommended_wired_limit(), wired_limit(), BatchGenerator, AND
        # nested cache-only calls (wired_limit_mb=None) (C5/C11).
        tiny = _make_tiny_llama(seed=131)
        cpu_stream = mx.default_stream(mx.cpu)
        wired_calls: list[int] = []
        current_wired = 4096

        def _fake_set_wired(val: int) -> int:
            nonlocal current_wired
            prev = current_wired
            current_wired = int(val)
            wired_calls.append(int(val))
            return prev

        with (
            patch.object(mx, "default_device", return_value=mx.gpu),
            patch.object(mx.metal, "is_available", return_value=True),
            patch.object(
                mx,
                "device_info",
                return_value={"max_recommended_working_set_size": 10_000_000_000},
            ),
            patch.object(mx, "set_wired_limit", side_effect=_fake_set_wired),
            patch.object(mx, "set_cache_limit", return_value=5678) as mock_cache,
        ):
            gpu_info = apply_memory_guard(cache_limit_gb=1.0, wired_limit_mb=0)
            try:
                mock_cache.assert_called_once_with(1_000_000_000)
                self.assertEqual(wired_calls, [0])
                self.assertTrue(gpu_info["wired_limit_applied"])
                self.assertTrue(gpu_info["preserve_wired_limit_applied"])
                self.assertEqual(gpu_info["wired_limit_bytes"], 0)
                self.assertEqual(gpu_info["prev_wired_limit_bytes"], 4096)

                # Nested cache-only call (wired_limit_mb=None) MUST keep preserve flag active!
                nested_cache = apply_memory_guard(
                    cache_limit_gb=0.25, wired_limit_mb=None
                )
                try:
                    self.assertTrue(mlx_utils._PRESERVE_WIRED_LIMIT)
                    self.assertFalse(nested_cache["preserve_wired_limit_applied"])
                    self.assertIsNone(mlx_utils.maybe_set_recommended_wired_limit())
                finally:
                    restore_memory_guard(nested_cache)
                self.assertTrue(mlx_utils._PRESERVE_WIRED_LIMIT)

                # Subsequent generation helpers MUST NOT raise wired limit!
                rec = mlx_utils.maybe_set_recommended_wired_limit()
                self.assertIsNone(rec)
                self.assertEqual(wired_calls, [0])

                with wired_limit(tiny, streams=[cpu_stream]):
                    self.assertEqual(current_wired, 0)
                self.assertEqual(current_wired, 0)

                bgen = BatchGenerator(tiny, stop_tokens=[[2]], stream=cpu_stream)
                self.assertEqual(current_wired, 0)
                bgen.close()
                self.assertEqual(current_wired, 0)
                self.assertEqual(wired_calls, [0])

                # Fractional MB converts accurately without truncating to 0.
                frac_info = apply_memory_guard(cache_limit_gb=None, wired_limit_mb=0.5)
                try:
                    self.assertEqual(frac_info["wired_limit_bytes"], 500_000)
                    self.assertEqual(current_wired, 500_000)
                finally:
                    restore_memory_guard(frac_info)
                self.assertEqual(current_wired, 0)
            finally:
                restore_memory_guard(gpu_info)

            # After restore_memory_guard, original wired limit and upstream
            # behavior are both restored.
            self.assertEqual(current_wired, 4096)
            rec_after = mlx_utils.maybe_set_recommended_wired_limit()
            self.assertEqual(rec_after, 4096)
            self.assertEqual(current_wired, 10_000_000_000)

        # C5/C11: Switching default_device to CPU before restore_memory_guard STILL
        # restores the previous Metal wired limit when Metal is available.
        current_wired = 8192
        dev_box = {"dev": mx.gpu}
        with (
            patch.object(mx, "default_device", side_effect=lambda: dev_box["dev"]),
            patch.object(mx.metal, "is_available", return_value=True),
            patch.object(mx, "set_wired_limit", side_effect=_fake_set_wired),
            patch.object(mx, "set_cache_limit", return_value=5678),
        ):
            sw_info = apply_memory_guard(cache_limit_gb=1.0, wired_limit_mb=0)
            self.assertEqual(current_wired, 0)
            dev_box["dev"] = mx.cpu
            restore_memory_guard(sw_info)
            self.assertEqual(current_wired, 8192)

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
                "--cache-limit-gb",
                "1.5",
            ]
        )
        self.assertEqual(parsed.cache_limit_gb, 1.5)
        self.assertFalse(parsed.no_memory_guard)


if __name__ == "__main__":
    unittest.main()
