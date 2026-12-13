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


def _rel_max_diff(a: mx.array, b: mx.array) -> float:
    a32 = a.astype(mx.float32)
    b32 = b.astype(mx.float32)
    denom = float(mx.abs(b32).max().item()) + 1e-9
    return float(mx.abs(a32 - b32).max().item()) / denom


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
        s0 = mx.random.normal((B, Hv, Dv, Dk)) * 0.1 if init_state else None
        wy = mx.random.normal((B, T, Hv, Dv))
        ws = mx.random.normal((B, Hv, Dv, Dk))
        mx.eval(q0, k0, v, a, b, A_log, dt_bias, wy, ws)
        if s0 is not None:
            mx.eval(s0)
        return q0, k0, v, a, b, A_log, dt_bias, s0, wy, ws

    def test_output_state_and_gradient_parity_with_ops(self):
        cases = [
            # B, T, Hk, Hv, Dk, Dv, init_state, hard
            (1, 37, 2, 4, 32, 32, False, False),
            (1, 64, 2, 4, 32, 32, True, False),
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

                def ref_fn(q0_, k0_, v_, a_, b_, A_log_, dt_bias_):
                    q, k = normalize_qk(q0_, k0_, inv_scale=Dk**-0.5, eps=1e-6)
                    g = compute_g(A_log_, a_, dt_bias_)
                    st = s0 if s0 is not None else mx.zeros((B, Hv, Dv, Dk))
                    y, s = gated_delta_ops(q, k, v_, g, mx.sigmoid(b_), st)
                    return (y * wy).sum() + (s * ws).sum(), y, s

                def chunked_fn(q0_, k0_, v_, a_, b_, A_log_, dt_bias_):
                    q, k = normalize_qk(q0_, k0_, inv_scale=Dk**-0.5, eps=1e-6)
                    y, s = gated_delta_update(
                        q,
                        k,
                        v_,
                        a_,
                        b_,
                        A_log_,
                        dt_bias_,
                        s0,
                        None,
                        use_kernel=False,
                    )
                    return (y * wy).sum() + (s * ws).sum(), y, s

                args = (q0, k0, v, a, b, A_log, dt_bias)
                _, yr, sr = ref_fn(*args)
                _, yn, sn = chunked_fn(*args)
                gr = mx.grad(lambda *x: ref_fn(*x)[0], argnums=tuple(range(7)))(*args)
                gn = mx.grad(lambda *x: chunked_fn(*x)[0], argnums=tuple(range(7)))(
                    *args
                )
                mx.eval(yr, sr, yn, sn, gr, gn)

                self.assertEqual(yn.dtype, yr.dtype)
                self.assertEqual(sn.dtype, mx.float32)
                self.assertLess(_rel_max_diff(yn, yr), 1e-4)
                self.assertLess(_rel_max_diff(sn, sr), 1e-4)
                for p_idx, (g_ref, g_new) in enumerate(zip(gr, gn)):
                    self.assertTrue(bool(mx.all(mx.isfinite(g_new)).item()))
                    self.assertLess(
                        _rel_max_diff(g_new, g_ref),
                        5e-4,
                        f"Gradient mismatch on input {p_idx}",
                    )

    def test_edge_lengths_and_bfloat16_output_dtype(self):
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

    def test_dispatch_uses_chunked_for_training_and_falls_back_when_guarded(self):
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
        with patch.object(
            recurrent, "gated_delta_chunked", wraps=gated_delta_chunked
        ) as spy_chunked:
            y, s = gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
            mx.eval(y, s)
            self.assertEqual(spy_chunked.call_count, 1)

        # Guarded cases fall back to gated_delta_ops without invoking chunked.
        mask = mx.ones((B, T), dtype=mx.bool_)
        a_vec = mx.random.normal((B, T, Hv, D))
        A_log_vec = mx.random.normal((Hv, 1))
        dt_bias_vec = mx.random.normal((Hv, D))

        with patch.object(
            recurrent, "gated_delta_chunked", wraps=gated_delta_chunked
        ) as spy_chunked:
            for kwargs in (
                {"mask": mask},
                {"lower_bound": -5.0},
                {"allow_neg_eigval": True},
            ):
                y, s = gated_delta_update(
                    q, k, v, a, b, A_log, dt_bias, use_kernel=False, **kwargs
                )
                mx.eval(y, s)
            # 4D vectorized gate also falls back to gated_delta_ops.
            y_v, s_v = gated_delta_update(
                q, k, v, a_vec, b, A_log_vec, dt_bias_vec, use_kernel=False
            )
            mx.eval(y_v, s_v)
            self.assertEqual(spy_chunked.call_count, 0)


if __name__ == "__main__":
    unittest.main()
