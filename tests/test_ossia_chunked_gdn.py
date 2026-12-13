# Copyright © 2026 midopa-dept

import unittest
from unittest.mock import patch

import mlx.core as mx

from mlx_lm.layers import recurrent
from mlx_lm.layers.recurrent import (
    compute_g,
    gated_delta_chunked,
    gated_delta_ops,
    gated_delta_update,
    normalize_qk,
)


def _abs_and_rel_diff(a: mx.array, b: mx.array) -> tuple[float, float]:
    a32 = a.astype(mx.float32)
    b32 = b.astype(mx.float32)
    abs_diff = float(mx.abs(a32 - b32).max().item())
    denom = float(mx.abs(b32).max().item()) + 1e-9
    return abs_diff, abs_diff / denom


class TestChunkedGatedDelta(unittest.TestCase):
    def _make_inputs(
        self,
        B: int,
        T: int,
        Hk: int,
        Hv: int,
        Dk: int,
        Dv: int,
        *,
        init_state: bool = False,
        hard: bool = False,
        seed: int = 0,
    ):
        mx.random.seed(seed)
        q0 = mx.random.normal((B, T, Hk, Dk))
        k0 = mx.random.normal((B, T, Hk, Dk))
        v = mx.random.normal((B, T, Hv, Dv))
        a = mx.random.normal((B, T, Hv))
        b = mx.random.normal((B, T, Hv))
        A_log = mx.random.normal((Hv,)) * 0.5
        dt_bias = mx.random.normal((Hv,)) * 0.5
        if hard:
            # Concentrated repeated keys with decay ~ 1 and beta ~ 1: stress-tests
            # forward substitution against Neumann-series cancellation instability.
            basis = mx.random.normal((3, Hk, Dk))
            k0 = basis[mx.random.randint(0, 3, (T,))][None] + 0.05 * mx.random.normal(
                (B, T, Hk, Dk)
            )
            A_log = mx.full((Hv,), -8.0)
            b = mx.full((B, T, Hv), 4.0)
        s0 = (
            mx.random.normal((B, Hv, Dv, Dk)) * 0.1
            if init_state
            else mx.zeros((B, Hv, Dv, Dk))
        )
        wy = mx.random.normal((B, T, Hv, Dv))
        ws = mx.random.normal((B, Hv, Dv, Dk))
        mx.eval(q0, k0, v, a, b, A_log, dt_bias, s0, wy, ws)
        return q0, k0, v, a, b, A_log, dt_bias, s0, wy, ws

    def test_output_state_and_all_8_gradients_parity_with_ops(self):
        cases = [
            # B, T, Hk, Hv, Dk, Dv, init_state, hard
            (1, 37, 2, 4, 32, 32, False, False),
            (1, 63, 2, 4, 32, 32, True, False),
            (1, 64, 2, 4, 32, 32, True, False),
            (1, 65, 2, 4, 32, 32, True, False),
            (2, 150, 2, 4, 32, 32, True, False),
            (1, 129, 2, 2, 32, 48, True, False),  # Hk == Hv and Dv != Dk
            (1, 133, 2, 4, 64, 64, False, True),  # hard concentrated keys
            (1, 200, 1, 2, 64, 64, True, True),  # hard + initial state + multi-chunk
        ]
        for idx, (B, T, Hk, Hv, Dk, Dv, init_state, hard) in enumerate(cases):
            with self.subTest(
                B=B, T=T, Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, init_state=init_state, hard=hard
            ):
                q0, k0, v, a, b, A_log, dt_bias, s0, wy, ws = self._make_inputs(
                    B,
                    T,
                    Hk,
                    Hv,
                    Dk,
                    Dv,
                    init_state=init_state,
                    hard=hard,
                    seed=100 + idx,
                )

                def ref_fn(q0_, k0_, v_, a_, b_, A_log_, dt_bias_, s0_):
                    q, k = normalize_qk(q0_, k0_, inv_scale=Dk**-0.5, eps=1e-6)
                    g = compute_g(A_log_, a_, dt_bias_)
                    y, s = gated_delta_ops(q, k, v_, g, mx.sigmoid(b_), s0_)
                    return (y * wy).sum() + (s * ws).sum(), y, s

                def chunked_fn(q0_, k0_, v_, a_, b_, A_log_, dt_bias_, s0_):
                    q, k = normalize_qk(q0_, k0_, inv_scale=Dk**-0.5, eps=1e-6)
                    y, s = gated_delta_update(
                        q,
                        k,
                        v_,
                        a_,
                        b_,
                        A_log_,
                        dt_bias_,
                        s0_ if init_state else None,
                        None,
                        use_kernel=False,
                    )
                    return (y * wy).sum() + (s * ws).sum(), y, s

                args = (q0, k0, v, a, b, A_log, dt_bias, s0)
                _, yr, sr = ref_fn(*args)
                _, yn, sn = chunked_fn(*args)
                argnums = tuple(range(8)) if init_state else tuple(range(7))
                gr = mx.grad(lambda *x: ref_fn(*x)[0], argnums=argnums)(*args)
                gn = mx.grad(lambda *x: chunked_fn(*x)[0], argnums=argnums)(*args)
                mx.eval(yr, sr, yn, sn, gr, gn)

                self.assertEqual(yn.dtype, yr.dtype)
                self.assertEqual(sn.dtype, mx.float32)
                abs_y, rel_y = _abs_and_rel_diff(yn, yr)
                abs_s, rel_s = _abs_and_rel_diff(sn, sr)
                self.assertLess(rel_y, 1e-4)
                self.assertLess(abs_y, 1e-3)
                self.assertLess(rel_s, 1e-4)
                self.assertLess(abs_s, 1e-3)
                for p_idx, (g_ref, g_new) in enumerate(zip(gr, gn)):
                    self.assertTrue(bool(mx.all(mx.isfinite(g_new)).item()))
                    _, rel_g = _abs_and_rel_diff(g_new, g_ref)
                    self.assertLess(
                        rel_g,
                        5e-4,
                        f"Gradient mismatch on input {p_idx}",
                    )

    def test_low_precision_parity_and_chunk_size_one(self):
        mx.random.seed(77)
        B, T, Hk, Hv, D = 1, 70, 2, 4, 32
        q0 = mx.random.normal((B, T, Hk, D))
        k0 = mx.random.normal((B, T, Hk, D))
        v0 = mx.random.normal((B, T, Hv, D))
        a0 = mx.random.normal((B, T, Hv))
        b0 = mx.random.normal((B, T, Hv))
        A_log = mx.random.normal((Hv,)) * 0.3
        dt_bias = mx.random.normal((Hv,)) * 0.3
        s0 = mx.random.normal((B, Hv, D, D)) * 0.1

        for dtype, rel_tol in ((mx.float16, 5e-3), (mx.bfloat16, 2e-2)):
            with self.subTest(dtype=str(dtype)):
                q, k = normalize_qk(
                    q0.astype(dtype),
                    k0.astype(dtype),
                    inv_scale=D**-0.5,
                    eps=1e-6,
                )
                v = v0.astype(dtype)
                a = a0.astype(dtype)
                b = b0.astype(dtype)
                g = compute_g(A_log, a, dt_bias)
                yr, sr = gated_delta_ops(q, k, v, g, mx.sigmoid(b), s0)
                yn, sn = gated_delta_update(
                    q, k, v, a, b, A_log, dt_bias, s0, use_kernel=False
                )
                mx.eval(yr, sr, yn, sn)
                self.assertEqual(yn.dtype, dtype)
                self.assertEqual(sn.dtype, mx.float32)
                self.assertLess(_abs_and_rel_diff(yn, yr)[1], rel_tol)
                self.assertLess(_abs_and_rel_diff(sn, sr)[1], rel_tol)

        # chunk_size=1 must also match ops reference exactly.
        q_f, k_f = normalize_qk(q0[:, :8], k0[:, :8], inv_scale=D**-0.5, eps=1e-6)
        log_g = (
            -mx.exp(A_log.astype(mx.float32)) * mx.nn.softplus(a0[:, :8] + dt_bias)
            if hasattr(mx, "nn")
            else -mx.exp(A_log.astype(mx.float32))
            * mx.log1p(mx.exp(a0[:, :8] + dt_bias))
        )
        beta = mx.sigmoid(b0[:, :8])
        y_c1, s_c1 = gated_delta_chunked(
            q_f, k_f, v0[:, :8], log_g, beta, s0, chunk_size=1
        )
        y_ref, s_ref = gated_delta_ops(q_f, k_f, v0[:, :8], mx.exp(log_g), beta, s0)
        mx.eval(y_c1, s_c1, y_ref, s_ref)
        self.assertLess(_abs_and_rel_diff(y_c1, y_ref)[0], 1e-5)
        self.assertLess(_abs_and_rel_diff(s_c1, s_ref)[0], 1e-5)

    def test_extreme_log_decay_avoids_prefix_subtraction_cancellation(self):
        # Local segment sums must preserve small local decay (-0.5) right after
        # an extreme negative log decay (-16777216.0) without fp32 rounding loss.
        q = mx.array([[[[1.0]], [[1.0]]]], dtype=mx.float32)
        k = mx.array([[[[1.0]], [[1.0]]]], dtype=mx.float32)
        v = mx.array([[[[1.0]], [[0.0]]]], dtype=mx.float32)
        log_g = mx.array([[[-16777216.0], [-0.5]]], dtype=mx.float32)
        beta = mx.array([[[0.5], [0.0]]], dtype=mx.float32)
        y_chunk, s_chunk = gated_delta_chunked(q, k, v, log_g, beta, chunk_size=64)
        y_ops, s_ops = gated_delta_ops(q, k, v, mx.exp(log_g), beta)
        mx.eval(y_chunk, s_chunk, y_ops, s_ops)
        self.assertTrue(bool(mx.all(mx.isfinite(y_chunk)).item()))
        self.assertTrue(bool(mx.all(mx.isfinite(s_chunk)).item()))
        self.assertAlmostEqual(
            float(s_chunk[0, 0, 0, 0].item()),
            float(s_ops[0, 0, 0, 0].item()),
            places=5,
        )

    def test_edge_lengths_and_shape_validation(self):
        mx.random.seed(42)
        for T in (0, 1, 7):
            with self.subTest(T=T):
                q = mx.random.normal((1, T, 2, 16)).astype(mx.bfloat16)
                k = mx.random.normal((1, T, 2, 16)).astype(mx.bfloat16)
                v = mx.random.normal((1, T, 4, 16)).astype(mx.bfloat16)
                log_g = -mx.abs(mx.random.normal((1, T, 4))) * 0.1
                beta = mx.sigmoid(mx.random.normal((1, T, 4)))
                y, s = gated_delta_chunked(q, k, v, log_g, beta, chunk_size=4)
                mx.eval(y, s)
                self.assertEqual(y.shape, (1, T, 4, 16))
                self.assertEqual(y.dtype, mx.bfloat16)
                self.assertEqual(s.shape, (1, 4, 16, 16))
                self.assertEqual(s.dtype, mx.float32)

        q = mx.zeros((1, 4, 3, 8))
        k = mx.zeros((1, 4, 3, 8))
        v = mx.zeros((1, 4, 4, 8))  # Hv=4 not divisible by Hk=3
        log_g = mx.zeros((1, 4, 4))
        beta = mx.zeros((1, 4, 4))
        with self.assertRaises(ValueError):
            gated_delta_chunked(q, k, v, log_g, beta)
        with self.assertRaises(ValueError):
            gated_delta_chunked(
                mx.zeros((1, 4, 2, 8)),
                mx.zeros((1, 4, 2, 8)),
                v,
                log_g,
                beta,
                state=mx.zeros((1, 4, 8, 9)),
            )

    def test_dispatch_chunked_fallback_and_mocked_kernel_paths(self):
        mx.random.seed(7)
        B, T, Hk, Hv, D = 1, 10, 2, 4, 32
        q, k = normalize_qk(
            mx.random.normal((B, T, Hk, D)),
            mx.random.normal((B, T, Hk, D)),
            inv_scale=D**-0.5,
            eps=1e-6,
        )
        v = mx.random.normal((B, T, Hv, D))
        a = mx.random.normal((B, T, Hv))
        b = mx.random.normal((B, T, Hv))
        A_log = mx.random.normal((Hv,))
        dt_bias = mx.random.normal((Hv,))

        # Training path (use_kernel=False, no mask/lower_bound/neg_eigval) uses chunked.
        with (
            patch.object(
                recurrent, "gated_delta_chunked", wraps=gated_delta_chunked
            ) as spy_chunked,
            patch.object(
                recurrent, "gated_delta_ops", wraps=gated_delta_ops
            ) as spy_ops,
        ):
            y, s = gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
            mx.eval(y, s)
            self.assertEqual(spy_chunked.call_count, 1)
            self.assertEqual(spy_ops.call_count, 0)

        # Guarded cases fall back to gated_delta_ops without invoking chunked.
        mask = mx.ones((B, T), dtype=mx.bool_)
        a_vec = mx.random.normal((B, T, Hv, D))
        A_log_vec = mx.random.normal((Hv, 1))
        dt_bias_vec = mx.random.normal((Hv, D))

        with (
            patch.object(
                recurrent, "gated_delta_chunked", wraps=gated_delta_chunked
            ) as spy_chunked,
            patch.object(
                recurrent, "gated_delta_ops", wraps=gated_delta_ops
            ) as spy_ops,
        ):
            for kwargs in (
                {"mask": mask},
                {"lower_bound": -5.0},
                {"allow_neg_eigval": True},
            ):
                y, s = gated_delta_update(
                    q, k, v, a, b, A_log, dt_bias, use_kernel=False, **kwargs
                )
                mx.eval(y, s)
            y_v, s_v = gated_delta_update(
                q, k, v, a_vec, b, A_log_vec, dt_bias_vec, use_kernel=False
            )
            mx.eval(y_v, s_v)
            self.assertEqual(spy_chunked.call_count, 0)
            self.assertEqual(spy_ops.call_count, 4)

        # Eval/kernel path (use_kernel=True on GPU) dispatches to gated_delta_kernel.
        sentinel = (mx.zeros((B, T, Hv, D)), mx.zeros((B, Hv, D, D)))
        with (
            patch.object(mx, "default_device", return_value=mx.gpu),
            patch.object(mx.metal, "is_available", return_value=True),
            patch.object(
                recurrent, "gated_delta_kernel", return_value=sentinel
            ) as mock_kernel,
            patch.object(
                recurrent, "gated_delta_chunked", wraps=gated_delta_chunked
            ) as spy_chunked,
        ):
            out = gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=True)
            self.assertIs(out, sentinel)
            self.assertEqual(mock_kernel.call_count, 1)
            self.assertEqual(spy_chunked.call_count, 0)


if __name__ == "__main__":
    unittest.main()
