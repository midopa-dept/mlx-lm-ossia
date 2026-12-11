# Copyright © 2024 Apple Inc.

import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.layers.moe import SwitchLinear
from mlx_lm.models import afm7, mistral3
from mlx_lm.models.afm7.layers import FusedLinear
from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
from mlx_lm.tuner.utils import (
    disable_adapters,
    linear_to_lora_layers,
    load_adapter_weights,
    load_adapters,
    print_trainable_parameters,
)


class TestTunerUtils(unittest.TestCase):
    def setUp(self):
        self.capturedOutput = StringIO()
        sys.stdout = self.capturedOutput

    def tearDown(self):
        sys.stdout = sys.__stdout__

    def test_quantized_print_trainable_parameters(self):
        model = MagicMock()
        quantized_linear = MagicMock(spec=nn.QuantizedLinear)
        quantized_linear.weight = MagicMock(size=1e6)
        quantized_linear.bits = 8
        lora_linear = MagicMock(spec=LoRALinear)
        lora_linear.weight = MagicMock(size=2e6)
        lora_linear.parameters.return_value = [lora_linear.weight]

        linear = MagicMock(spec=nn.Linear)
        linear.weight = MagicMock(size=3e6)
        linear.parameters.return_value = [linear.weight]

        model.leaf_modules.return_value = {
            "quantized_linear": quantized_linear,
            "lora_linear": lora_linear,
            "linear": linear,
        }

        model.trainable_parameters.return_value = {
            "layer1.weight": MagicMock(size=1e6),
            "layer3.weight": MagicMock(size=2e6),
        }
        expected_output_8bits = "Trainable parameters: 33.333% (3.000M/9.000M)\n"
        print_trainable_parameters(model)
        self.assertEqual(self.capturedOutput.getvalue(), expected_output_8bits)
        self.capturedOutput.truncate(0)
        self.capturedOutput.seek(0)

        quantized_linear.weight = MagicMock(size=1e6)
        quantized_linear.bits = 4
        expected_output_4bits = "Trainable parameters: 23.077% (3.000M/13.000M)\n"
        print_trainable_parameters(model)
        self.assertEqual(self.capturedOutput.getvalue(), expected_output_4bits)
        self.capturedOutput.truncate(0)
        self.capturedOutput.seek(0)

    def test_print_trainable_parameters(self):
        model = MagicMock()
        linear1 = MagicMock(spec=nn.Linear)
        linear1.weight = MagicMock(size=1e6)
        linear1.parameters.return_value = [linear1.weight]
        linear2 = MagicMock(spec=nn.Linear)
        linear2.weight = MagicMock(size=2e6)
        linear2.parameters.return_value = [linear2.weight]
        lora_linear = MagicMock(spec=LoRALinear)
        lora_linear.weight = MagicMock(size=3e6)
        lora_linear.parameters.return_value = [lora_linear.weight]
        model.leaf_modules.return_value = {
            "linear1": linear1,
            "linear2": linear2,
            "lora_linear": lora_linear,
        }

        model.trainable_parameters.return_value = {
            "layer1.weight": MagicMock(size=1e6),
            "layer3.weight": MagicMock(size=2e6),
        }
        expected_output = "Trainable parameters: 50.000% (3.000M/6.000M)\n"
        print_trainable_parameters(model)
        self.assertEqual(self.capturedOutput.getvalue(), expected_output)


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 3, bias=False)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [TinyLayer()]


def _make_adapter(weights):
    path = Path(tempfile.mkdtemp())
    config = {
        "fine_tune_type": "lora",
        "num_layers": 1,
        "lora_parameters": {
            "keys": ["proj"],
            "rank": 2,
            "scale": 1.0,
            "dropout": 0.0,
        },
    }
    (path / "adapter_config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / "adapters.safetensors"), weights)
    return path


LORA_PARAMETERS = {"rank": 2, "scale": 1.0, "dropout": 0.0}


def _mistral3() -> nn.Module:
    text_config = {
        "model_type": "mistral",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "rms_norm_eps": 1e-5,
    }
    args = mistral3.ModelArgs.from_dict(
        {"model_type": "mistral3", "text_config": text_config}
    )
    return mistral3.Model(args)


def _mistral3_lora_weights() -> dict[str, mx.array]:
    model = _mistral3()
    linear_to_lora_layers(model, 2, LORA_PARAMETERS)
    weights = {
        k: mx.random.normal(v.shape)
        for k, v in tree_flatten(model.parameters())
        if k.endswith(("lora_a", "lora_b"))
    }
    assert all(k.startswith("model.language_model.") for k in weights)
    return weights


def _older_names(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    older = {}
    for k, v in weights.items():
        if k.startswith("lm_head."):
            k = "language_model." + k
        older[k.replace("model.language_model.", "language_model.model.", 1)] = v
    return older


def _mistral3_adapter(weights: dict[str, mx.array], lora_parameters: dict) -> Path:
    path = Path(tempfile.mkdtemp())
    config = {
        "fine_tune_type": "lora",
        "num_layers": 2,
        "lora_parameters": lora_parameters,
    }
    (path / "adapter_config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / "adapters.safetensors"), weights)
    return path


class TestLoadAdapters(unittest.TestCase):
    def test_unknown_tensor_name_raises(self):
        path = _make_adapter(
            {
                "layers.0.proj.lora_a": mx.zeros((4, 2)),
                "layers.0.proj.lora_b": mx.zeros((2, 3)),
                "layers.0.proj.lora_typo": mx.zeros((1,)),
            }
        )
        with self.assertRaises(ValueError) as cm:
            load_adapters(TinyModel(), path)
        self.assertIn("lora_typo", str(cm.exception))

    def test_wrong_tensor_shape_raises(self):
        path = _make_adapter(
            {
                "layers.0.proj.lora_a": mx.zeros((5, 2)),
                "layers.0.proj.lora_b": mx.zeros((2, 3)),
            }
        )
        with self.assertRaises(ValueError) as cm:
            load_adapters(TinyModel(), path)
        self.assertIn("shape", str(cm.exception))

    def test_valid_adapter_loads(self):
        path = _make_adapter(
            {
                "layers.0.proj.lora_a": mx.zeros((4, 2)),
                "layers.0.proj.lora_b": mx.zeros((2, 3)),
            }
        )
        model = load_adapters(TinyModel(), path)
        self.assertIsInstance(model, nn.Module)

    def test_base_weight_tensor_rejected(self):
        path = _make_adapter(
            {
                "layers.0.proj.lora_a": mx.zeros((4, 2)),
                "layers.0.proj.lora_b": mx.zeros((2, 3)),
                "layers.0.proj.linear.weight": mx.full((3, 4), 42.0),
            }
        )
        with self.assertRaises(ValueError) as cm:
            load_adapters(TinyModel(), path)
        self.assertIn("linear.weight", str(cm.exception))

    def test_valid_dora_adapter_loads(self):
        path = Path(tempfile.mkdtemp())
        config = {
            "fine_tune_type": "dora",
            "num_layers": 1,
            "lora_parameters": {
                "keys": ["proj"],
                "rank": 2,
                "scale": 1.0,
                "dropout": 0.0,
            },
        }
        (path / "adapter_config.json").write_text(json.dumps(config))
        mx.save_safetensors(
            str(path / "adapters.safetensors"),
            {
                "layers.0.proj.lora_a": mx.zeros((4, 2)),
                "layers.0.proj.lora_b": mx.zeros((2, 3)),
                "layers.0.proj.m": mx.zeros((3,)),
            },
        )
        model = load_adapters(TinyModel(), path)
        self.assertIsInstance(model, nn.Module)

    def test_adapter_saved_under_older_layer_names_loads(self):
        adapters = _mistral3_lora_weights()
        path = _mistral3_adapter(_older_names(adapters), LORA_PARAMETERS)
        loaded = dict(tree_flatten(load_adapters(_mistral3(), path).parameters()))
        for k, v in adapters.items():
            self.assertTrue(mx.array_equal(loaded[k], v), k)

    def test_lm_head_adapter_saved_under_older_names_loads(self):
        model = _mistral3()
        linear_to_lora_layers(model, 2, {**LORA_PARAMETERS, "keys": ["lm_head"]})
        adapters = {
            k: mx.random.normal(v.shape)
            for k, v in tree_flatten(model.parameters())
            if k.endswith(("lora_a", "lora_b"))
        }
        older_keys = {**LORA_PARAMETERS, "keys": ["language_model.lm_head"]}
        path = _mistral3_adapter(_older_names(adapters), older_keys)
        loaded = dict(tree_flatten(load_adapters(_mistral3(), path).parameters()))
        for k, v in adapters.items():
            self.assertTrue(mx.array_equal(loaded[k], v), k)


class TestLoadAdapterWeights(unittest.TestCase):
    def test_older_layer_names_load(self):
        adapters = _mistral3_lora_weights()
        path = Path(tempfile.mkdtemp()) / "adapters.safetensors"
        mx.save_safetensors(str(path), _older_names(adapters))

        model = _mistral3()
        linear_to_lora_layers(model, 2, LORA_PARAMETERS)
        load_adapter_weights(model, path=path, fine_tune_type="lora")
        loaded = dict(tree_flatten(model.parameters()))
        for k, v in adapters.items():
            self.assertTrue(mx.array_equal(loaded[k], v), k)

    def test_unknown_tensor_name_raises(self):
        path = Path(tempfile.mkdtemp()) / "adapters.safetensors"
        mx.save_safetensors(
            str(path),
            {
                "layers.0.proj.lora_a": mx.zeros((4, 2)),
                "layers.0.proj.lora_b": mx.zeros((2, 3)),
                "layers.0.proj.lora_typo": mx.zeros((1,)),
            },
        )
        model = TinyModel()
        linear_to_lora_layers(model, 1, {"keys": ["proj"], **LORA_PARAMETERS})
        with self.assertRaises(ValueError) as cm:
            load_adapter_weights(model, path=path, fine_tune_type="lora")
        self.assertIn("lora_typo", str(cm.exception))

    def test_afm7_fused_lora_indexed_tensors_load_and_reject_invalid(self):
        mx.random.seed(7)
        args = afm7.ModelArgs(
            model_type="afm7",
            vocab_size=32,
            hidden_dim=32,
            num_layers=1,
            num_kv_reuse_layers=0,
            num_heads=4,
            num_kv_heads=2,
        )
        model = afm7.Model(args)
        model.freeze()
        linear_to_lora_layers(model, -1, {"rank": 2, "scale": 2.0, "dropout": 0.0})
        trainable = dict(tree_flatten(model.trainable_parameters()))
        self.assertEqual(len(trainable), 14)

        perturbed = {k: mx.random.normal(v.shape) for k, v in trainable.items()}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "adapters.safetensors"
            mx.save_safetensors(str(path), perturbed)
            load_adapter_weights(model, path=path, fine_tune_type="lora")
            loaded = dict(tree_flatten(model.trainable_parameters()))
            for k, expected in perturbed.items():
                self.assertTrue(mx.array_equal(loaded[k], expected), k)

            bad_path = Path(tmpdir) / "bad.safetensors"
            mx.save_safetensors(
                str(bad_path),
                {
                    **perturbed,
                    "model.layers.0.self_attn.qkv_proj.weight.0": mx.zeros((1,)),
                },
            )
            with self.assertRaises(ValueError) as cm:
                load_adapter_weights(model, path=bad_path, fine_tune_type="lora")
            self.assertIn("weight.0", str(cm.exception))


class TestDisableAdapters(unittest.TestCase):
    def test_lora_linear_and_quantized_linear(self):
        mx.random.seed(0)
        x = mx.random.normal((2, 32))

        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                base = nn.Linear(32, 16, bias=True)
                if quantized:
                    base = base.to_quantized(group_size=32, bits=4)
                expected = base(x)
                mx.eval(expected)

                adapter = LoRALinear.from_base(base, r=4, scale=2.5)
                adapter.lora_b = mx.random.normal(adapter.lora_b.shape)
                adapted = adapter(x)
                mx.eval(adapted)
                self.assertFalse(mx.allclose(adapted, expected))

                with disable_adapters(adapter) as disabled:
                    self.assertIs(disabled, adapter)
                    out = adapter(x)
                    mx.eval(out)
                    self.assertTrue(mx.array_equal(out, expected))

                self.assertEqual(adapter.scale, 2.5)
                restored = adapter(x)
                mx.eval(restored)
                self.assertTrue(mx.array_equal(restored, adapted))

    def test_lora_switch_linear(self):
        mx.random.seed(1)
        x = mx.random.normal((2, 1, 32))
        indices = mx.array([[0], [1]], dtype=mx.uint32)

        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                base = SwitchLinear(32, 16, num_experts=2, bias=False)
                if quantized:
                    base = base.to_quantized(group_size=32, bits=4)
                expected = base(x, indices)
                mx.eval(expected)

                adapter = LoRASwitchLinear.from_base(base, r=4, scale=3.0)
                adapter.lora_b = mx.random.normal(adapter.lora_b.shape)
                adapted = adapter(x, indices)
                mx.eval(adapted)
                self.assertFalse(mx.allclose(adapted, expected))

                with disable_adapters(adapter):
                    out = adapter(x, indices)
                    mx.eval(out)
                    self.assertTrue(mx.array_equal(out, expected))

                self.assertEqual(adapter.scale, 3.0)
                restored = adapter(x, indices)
                mx.eval(restored)
                self.assertTrue(mx.array_equal(restored, adapted))

    def test_lora_embedding(self):
        mx.random.seed(2)
        tokens = mx.array([0, 3, 5])
        hidden = mx.random.normal((3, 16))

        base = nn.Embedding(8, 16)
        expected_emb = base(tokens)
        expected_lin = base.as_linear(hidden)
        mx.eval(expected_emb, expected_lin)

        adapter = LoRAEmbedding.from_base(base, r=4, scale=4.0)
        adapter.lora_b = mx.random.normal(adapter.lora_b.shape)
        adapted_emb = adapter(tokens)
        adapted_lin = adapter.as_linear(hidden)
        mx.eval(adapted_emb, adapted_lin)
        self.assertFalse(mx.allclose(adapted_emb, expected_emb))
        self.assertFalse(mx.allclose(adapted_lin, expected_lin))

        with disable_adapters(adapter):
            out_emb = adapter(tokens)
            out_lin = adapter.as_linear(hidden)
            mx.eval(out_emb, out_lin)
            self.assertTrue(mx.array_equal(out_emb, expected_emb))
            self.assertTrue(mx.array_equal(out_lin, expected_lin))

        self.assertEqual(adapter.scale, 4.0)
        self.assertTrue(mx.array_equal(adapter(tokens), adapted_emb))
        self.assertTrue(mx.array_equal(adapter.as_linear(hidden), adapted_lin))

    def test_fused_lora_linear(self):
        mx.random.seed(3)
        x = mx.random.normal((2, 16))
        base = FusedLinear(16, [8, 8])
        expected = base(x)
        mx.eval(*expected)

        adapter = base.to_lora(r=4, scale=2.0)
        adapter.lora_b = [mx.random.normal(b.shape) for b in adapter.lora_b]
        adapted = adapter(x)
        mx.eval(*adapted)
        self.assertFalse(mx.allclose(adapted[0], expected[0]))

        with disable_adapters(adapter):
            out = adapter(x)
            mx.eval(*out)
            for yi, ei in zip(out, expected):
                self.assertTrue(mx.array_equal(yi, ei))

        self.assertEqual(adapter.scale, 2.0)

    def test_restores_on_exception_nested_and_lazy_eval(self):
        mx.random.seed(4)

        class ModelWithScale(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = 0.25
                self.proj = LoRALinear.from_base(nn.Linear(8, 4), r=2, scale=5.0)
                self.proj.lora_b = mx.random.normal(self.proj.lora_b.shape)

            def __call__(self, x):
                return self.scale * self.proj(x)

        model = ModelWithScale()
        x = mx.random.normal((2, 8))
        expected = model.scale * model.proj.linear(x)
        mx.eval(expected)

        # Exception inside the block must still restore scales.
        with self.assertRaises(RuntimeError):
            with disable_adapters(model):
                self.assertEqual(model.proj.scale, 0.0)
                self.assertEqual(model.scale, 0.25)
                raise RuntimeError("boom")
        self.assertEqual(model.proj.scale, 5.0)
        self.assertEqual(model.scale, 0.25)

        # Nested contexts and lazy evaluation after exiting the context.
        with disable_adapters(model):
            with disable_adapters(model):
                lazy_out = model(x)
            self.assertEqual(model.proj.scale, 0.0)
        self.assertEqual(model.proj.scale, 5.0)
        mx.eval(lazy_out)
        self.assertTrue(mx.array_equal(lazy_out, expected))

    def test_rejects_dora_without_mutating_lora_scales(self):
        for dora_module in (
            DoRALinear.from_base(nn.Linear(8, 4), r=2, scale=2.0),
            DoRAEmbedding.from_base(nn.Embedding(8, 4), r=2, scale=2.0),
        ):
            with self.subTest(module=type(dora_module).__name__):
                with self.assertRaises(ValueError):
                    with disable_adapters(dora_module):
                        pass

        class MixedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora = LoRALinear.from_base(nn.Linear(8, 4), r=2, scale=3.5)
                self.dora = DoRALinear.from_base(nn.Linear(8, 4), r=2, scale=2.0)

        mixed = MixedModel()
        with self.assertRaises(ValueError):
            with disable_adapters(mixed):
                pass
        # Validation runs before any mutation, so lora.scale stays intact.
        self.assertEqual(mixed.lora.scale, 3.5)

    def test_short_circuits_fp16_overflow_and_preserves_rng(self):
        # Large fp16 LoRA weights overflow to inf; short-circuiting avoids 0 * inf = nan.
        x = mx.ones((1, 2), dtype=mx.float16)

        lin = nn.Linear(2, 1, bias=False)
        lin.weight = mx.ones((1, 2), dtype=mx.float16)
        lora_lin = LoRALinear.from_base(lin, r=1, dropout=0.5, scale=2.0)
        lora_lin.lora_a = mx.full((2, 1), 200.0, dtype=mx.float16)
        lora_lin.lora_b = mx.full((1, 1), 200.0, dtype=mx.float16)
        with disable_adapters(lora_lin):
            out = lora_lin(x)
            mx.eval(out)
            self.assertTrue(mx.array_equal(out, lin(x)))

        # SwitchLinear fp16 overflow check.
        sw = SwitchLinear(2, 1, num_experts=1, bias=False)
        sw.weight = mx.ones((1, 1, 2), dtype=mx.float16)
        lora_sw = LoRASwitchLinear.from_base(sw, r=1, dropout=0.5, scale=2.0)
        lora_sw.lora_a = mx.full((1, 1, 2), 200.0, dtype=mx.float16)
        lora_sw.lora_b = mx.full((1, 1, 1), 200.0, dtype=mx.float16)
        idx = mx.array([[0]], dtype=mx.uint32)
        with disable_adapters(lora_sw):
            out_sw = lora_sw(x[:, None, :], idx)
            mx.eval(out_sw)
            self.assertTrue(mx.array_equal(out_sw, sw(x[:, None, :], idx)))

        # Embedding (__call__ and as_linear) fp16 overflow check.
        emb = nn.Embedding(2, 2)
        emb.weight = mx.ones((2, 2), dtype=mx.float16)
        lora_emb = LoRAEmbedding.from_base(emb, r=1, dropout=0.5, scale=2.0)
        lora_emb.lora_a = mx.full((2, 1), 200.0, dtype=mx.float16)
        lora_emb.lora_b = mx.full((1, 2), 200.0, dtype=mx.float16)
        toks = mx.array([0, 1])
        with disable_adapters(lora_emb):
            out_emb = lora_emb(toks)
            out_as_lin = lora_emb.as_linear(x)
            mx.eval(out_emb, out_as_lin)
            self.assertTrue(mx.array_equal(out_emb, emb(toks)))
            self.assertTrue(mx.array_equal(out_as_lin, emb.as_linear(x)))

        # FusedLoRALinear fp16 overflow check.
        fused = FusedLinear(2, [1, 1])
        fused.weight = mx.ones((2, 2), dtype=mx.float16)
        lora_fused = fused.to_lora(r=1, dropout=0.5, scale=2.0)
        lora_fused.lora_a = [mx.full((2, 1), 200.0, dtype=mx.float16)] * 2
        lora_fused.lora_b = [mx.full((1, 1), 200.0, dtype=mx.float16)] * 2
        with disable_adapters(lora_fused):
            out_fused = lora_fused(x)
            mx.eval(*out_fused)
            for yi, ei in zip(out_fused, fused(x)):
                self.assertTrue(mx.array_equal(yi, ei))

        # Dropout in train mode must not advance RNG state while disabled.
        lora_lin.train()
        mx.random.seed(13)
        mx.eval(lin(x))
        expected_rand = mx.random.uniform(shape=(4,))
        mx.eval(expected_rand)

        mx.random.seed(13)
        with disable_adapters(lora_lin):
            mx.eval(lora_lin(x))
        actual_rand = mx.random.uniform(shape=(4,))
        mx.eval(actual_rand)
        self.assertTrue(mx.array_equal(actual_rand, expected_rand))

    def test_restores_scales_on_mid_entry_failure_and_shared_module(self):
        class ReadOnlyAdapter(nn.Module):
            lora_a = lora_b = True

            @property
            def scale(self):
                return 7.0

            def fuse(self):
                return None

        model = nn.Module()
        model.normal = LoRALinear.from_base(nn.Linear(8, 4), r=2, scale=5.0)
        model.locked = ReadOnlyAdapter()

        with self.assertRaises(AttributeError):
            with disable_adapters(model):
                pass
        self.assertEqual(model.normal.scale, 5.0)

        # Shared adapter referenced twice must still disable and restore cleanly.
        shared = nn.Module()
        lora = LoRALinear.from_base(nn.Linear(8, 4), r=2, scale=6.0)
        shared.a = lora
        shared.b = lora
        with disable_adapters(shared):
            self.assertEqual(lora.scale, 0.0)
        self.assertEqual(lora.scale, 6.0)


if __name__ == "__main__":
    unittest.main()
