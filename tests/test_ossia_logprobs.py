# Copyright © 2026 midopa-dept

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.models import afm7, llama
from mlx_lm.ossia import (
    LoRAConfig,
    PreferencePair,
    TokenizedSequence,
    apply_lora,
    build_preference_pairs,
    collate_sequences,
    enable_grad_checkpoint,
    encode_prompt,
    mean_logprobs,
    per_token_logprobs_from_logits,
    precompute_ref_logprobs,
    sanitize_model_path,
    save_adapter,
    sequence_logprobs,
)
from mlx_lm.tuner.utils import _is_lora_adapter, disable_adapters, load_adapters


def _make_tiny_llama(
    seed: int = 0,
    vocab_size: int = 64,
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
                self.assertLess(max_diff, 1e-5)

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


if __name__ == "__main__":
    unittest.main()
