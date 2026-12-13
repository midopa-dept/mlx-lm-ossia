# Copyright © 2025 Apple Inc.

from functools import partial
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.kernels.ssm import ssm_update_kernel

__all__ = [
    "compute_dt",
    "compute_g",
    "compute_lower_bound_g",
    "create_ssm_mask",
    "gated_delta_chunked",
    "gated_delta_ops",
    "gated_delta_update",
    "normalize_qk",
    "segsum",
    "ssm_attn",
    "ssm_update",
]


@partial(mx.compile, shapeless=True)
def compute_g(A_log, a, dt_bias):
    return mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))


@partial(mx.compile, shapeless=True)
def compute_lower_bound_g(A_log, a, dt_bias, lower_bound):
    return mx.exp(
        lower_bound
        * mx.sigmoid(
            mx.exp(A_log.astype(mx.float32)) * (a.astype(mx.float32) + dt_bias)
        )
    )


def normalize_qk(
    q: mx.array, k: mx.array, *, inv_scale: float, eps: float
) -> Tuple[mx.array, mx.array]:
    """L2-normalize q/k and fold the ``head_dim**-0.5`` readout scale into q.

    ``eps`` is the reference l2norm eps, which is added to sum(x^2).
    ``mx.fast.rms_norm`` adds it to mean(x^2), so scale it by ``inv_scale**2``.
    """
    rms_eps = eps * inv_scale**2
    q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
    k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
    return q, k


@mx.compile
def _gated_delta_step_ops(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """
    Ops-based reference implementation for a single recurrent step.

    Shapes:
      - q, k: [B, H, Dk]
      - v: [B, H, Dv]
      - g: [B, H] or [B, H, Dk]
      - beta: [B, H]
      - state: [B, H, Dv, Dk]
    Returns:
      - y: [B, H, Dv]
      - new_state: [B, H, Dv, Dk]
    """

    # Decay
    old_state = state
    if g.ndim == 2:
        decay = g[..., None, None]
    elif g.ndim == 3:
        decay = g[..., None, :]
    else:
        raise ValueError(f"Unsupported gating shape {g.shape}")
    state = state * decay
    kv_mem = (state * k[..., None, :]).sum(axis=-1)  # [B, H, Dv]
    delta = (v - kv_mem) * beta[..., None]  # [B, H, Dv]
    state = state + k[..., None, :] * delta[..., None]
    # Output projection along key dim with q
    y = (state * q[..., None, :]).sum(axis=-1)  # [B, H, Dv]

    if mask is not None:
        mask = mx.expand_dims(mask, axis=(1, 2, 3))
        state = mx.where(mask, state, old_state)
    return y.astype(q.dtype), state


def gated_delta_ops(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """
    Ops-based reference implementation for prompt prefill (sequential loop).
    Supports both scalar and vectorized gating.

    Shapes:
      - q, k: [B, T, Hk, Dk]
      - v: [B, T, Hv, Dv]
      - g: [B, T, Hv] (scalar) or [B, T, Hv, Dk] (vectorized)
      - beta: [B, T, Hv]
      - state: [B, Hv, Dv, Dk]
    Returns:
      - y: [B, T, Hv, Dv]
      - state: [B, Hv, Dv, Dk]
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    if (repeat_factor := Hv // Hk) > 1:
        q = mx.repeat(q, repeat_factor, -2)
        k = mx.repeat(k, repeat_factor, -2)

    ys = []
    for t in range(T):
        y, state = _gated_delta_step_ops(
            q[:, t],
            k[:, t],
            v[:, t],
            g[:, t],
            beta[:, t],
            state,
            None if mask is None else mask[:, t],
        )
        ys.append(y)
    y = mx.stack(ys, axis=1)
    return y, state


def gated_delta_chunked(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    chunk_size: int = 64,
) -> Tuple[mx.array, mx.array]:
    """Chunked gated delta rule recurrence for differentiable training.

    Divides the sequence into chunks of size ``chunk_size`` (default 64),
    inverts the strictly lower-triangular intra-chunk coupling matrix
    ``(I + A)^{-1}`` via forward substitution in float32, and propagates only
    chunk boundary states sequentially (``ceil(T / chunk_size)`` steps instead
    of ``T`` steps). All operations are standard differentiable MLX ops.

    Domain:
      - ``log_g`` should contain finite non-positive log-decay values (as
        produced by ``-exp(A_log) * softplus(a + dt_bias)``). Intra-chunk
        pairwise log-decay differences use local segment sums rather than
        prefix subtraction to avoid float32 cancellation under large negative
        decays.

    Shapes:
      - q, k: ``[B, T, Hk, Dk]`` (normalized via ``normalize_qk``)
      - v: ``[B, T, Hv, Dv]``
      - log_g: ``[B, T, Hv]`` (per-head log decay)
      - beta: ``[B, T, Hv]``
      - state: ``[B, Hv, Dv, Dk]`` or ``None``
    Returns:
      - y: ``[B, T, Hv, Dv]`` (same dtype as ``q``)
      - state: ``[B, Hv, Dv, Dk]`` (float32)
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D q, k, v; got shapes {q.shape}, {k.shape}, {v.shape}."
        )
    if k.shape != q.shape:
        raise ValueError(f"q and k shapes must match; got {q.shape} vs {k.shape}.")
    B, T, Hk, Dk = q.shape
    if v.shape[:2] != (B, T):
        raise ValueError(f"v batch/time shape {v.shape[:2]} does not match q {(B, T)}.")
    Hv, Dv = v.shape[-2:]
    if Hk <= 0 or Hv <= 0 or Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be a positive multiple of Hk ({Hk}).")
    if log_g.shape != (B, T, Hv):
        raise ValueError(f"Expected log_g shape {(B, T, Hv)}, got {log_g.shape}.")
    if beta.shape != (B, T, Hv):
        raise ValueError(f"Expected beta shape {(B, T, Hv)}, got {beta.shape}.")
    if state is not None and state.shape != (B, Hv, Dv, Dk):
        raise ValueError(f"Expected state shape {(B, Hv, Dv, Dk)}, got {state.shape}.")

    out_dtype = q.dtype
    f32 = mx.float32

    if T == 0:
        out_state = (
            mx.zeros((B, Hv, Dv, Dk), dtype=f32) if state is None else state.astype(f32)
        )
        return mx.zeros((B, 0, Hv, Dv), dtype=out_dtype), out_state

    if (repeat_factor := Hv // Hk) > 1:
        q = mx.repeat(q, repeat_factor, -2)
        k = mx.repeat(k, repeat_factor, -2)

    q = q.transpose(0, 2, 1, 3).astype(f32)
    k = k.transpose(0, 2, 1, 3).astype(f32)
    v = v.transpose(0, 2, 1, 3).astype(f32)
    log_g = log_g.transpose(0, 2, 1).astype(f32)
    beta = beta.transpose(0, 2, 1).astype(f32)

    C = min(chunk_size, T)
    pad = (C - T % C) % C
    if pad:
        q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
        k = mx.pad(k, [(0, 0), (0, 0), (0, pad), (0, 0)])
        v = mx.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)])
        log_g = mx.pad(log_g, [(0, 0), (0, 0), (0, pad)])
        beta = mx.pad(beta, [(0, 0), (0, 0), (0, pad)])

    num_chunks = (T + pad) // C
    q = q.reshape(B, Hv, num_chunks, C, Dk)
    k = k.reshape(B, Hv, num_chunks, C, Dk)
    v = v.reshape(B, Hv, num_chunks, C, Dv)
    beta = beta.reshape(B, Hv, num_chunks, C)
    log_g_chunk = log_g.reshape(B, Hv, num_chunks, C)
    gc = mx.cumsum(log_g_chunk, axis=-1)

    tril = mx.tril(mx.ones((C, C), dtype=mx.bool_), 0)
    strict = mx.tril(mx.ones((C, C), dtype=mx.bool_), -1)
    # Local segment sums sum_{m=j+1..i} log_g[m] for j <= i avoid prefix
    # subtraction cancellation under extreme negative log decays.
    g_rep = mx.broadcast_to(log_g_chunk[..., :, None], (B, Hv, num_chunks, C, C))
    diff = mx.cumsum(mx.where(strict, g_rep, 0.0), axis=-2)
    decay = mx.where(tril, mx.exp(mx.where(tril, diff, 0.0)), 0.0)

    kb = k * beta[..., None]
    vb = v * beta[..., None]
    a = mx.where(strict, (kb @ k.swapaxes(-1, -2)) * decay, 0.0)

    # Invert (I + A) via forward substitution (row by row) rather than a
    # Neumann power series, avoiding fp32 cancellation under repeated keys
    # when decay ~ 1 and beta ~ 1.
    eye = mx.eye(C, dtype=f32)
    rows = [mx.broadcast_to(eye[0], a.shape[:-2] + (C,))]
    for i in range(1, C):
        prev = mx.stack(rows, axis=-2)
        rows.append(eye[i] - (a[..., i : i + 1, :i] @ prev)[..., 0, :])
    t_inv = mx.stack(rows, axis=-2)

    u = t_inv @ vb
    w = t_inv @ (kb * mx.exp(gc)[..., None])

    s = (
        mx.zeros((B, Hv, Dk, Dv), dtype=f32)
        if state is None
        else state.astype(f32).swapaxes(-1, -2)
    )
    intra = (q @ k.swapaxes(-1, -2)) * decay

    outs = []
    for i in range(num_chunks):
        qi = q[:, :, i]
        ki = k[:, :, i]
        gi = gc[:, :, i]
        tail_decay = mx.exp(diff[:, :, i, -1, :])
        v_new = u[:, :, i] - w[:, :, i] @ s
        o = (qi * mx.exp(gi)[..., None]) @ s + intra[:, :, i] @ v_new
        outs.append(o)
        glast = gi[..., -1]
        s = (
            s * mx.exp(glast)[..., None, None]
            + (ki * tail_decay[..., None]).swapaxes(-1, -2) @ v_new
        )

    y = mx.concatenate(outs, axis=2)[:, :, :T]
    return y.transpose(0, 2, 1, 3).astype(out_dtype), s.swapaxes(-1, -2)


def gated_delta_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
    *,
    use_kernel: bool = True,
    lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
) -> Tuple[mx.array, mx.array]:
    """Gated delta rule recurrence.

    Contract: callers normalize q/k with ``normalize_qk``, which folds the
    ``Dk**-0.5`` readout scale into q. The helper applies no scale of its own.

    Set ``allow_neg_eigval`` to put beta in [0, 2] instead of [0, 1].
    """
    beta = mx.sigmoid(b)
    if allow_neg_eigval:
        beta = beta * 2.0

    # Use the differentiable chunked recurrence during training (use_kernel=False)
    # for scalar per-head decay without masks, avoiding O(T) Python-loop state
    # retention on backward passes (e.g., Qwen3.5 and Qwen3-Next).
    if (
        not use_kernel
        and mask is None
        and lower_bound is None
        and not allow_neg_eigval
        and a.ndim == 3
        and A_log.ndim == 1
        and dt_bias.ndim == 1
        and q.shape[1] > 1
    ):
        log_g = -mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias)
        return gated_delta_chunked(q, k, v, log_g, beta, state)

    if lower_bound is None:
        g = compute_g(A_log, a, dt_bias)
    else:
        g = compute_lower_bound_g(A_log, a, dt_bias, lower_bound)
    if state is None:
        B, _, Hk, Dk = q.shape
        Hv, Dv = v.shape[-2:]
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    if (
        not use_kernel
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or k.shape[-1] < 32
        or k.shape[-1] % 32 != 0
    ):
        return gated_delta_ops(q, k, v, g, beta, state, mask)
    return gated_delta_kernel(q, k, v, g, beta, state, mask)


@mx.compile
def compute_dt(dt, dt_bias, time_step_limit):
    dt = dt.astype(mx.float32)
    dt = nn.softplus(dt + dt_bias)
    return mx.clip(dt, time_step_limit[0], time_step_limit[1])


def segsum(x, mask=None):
    l = x.shape[-1]
    if mask is not None:
        mask = mx.expand_dims(mask, 1)
        x = x * mask
    x = mx.repeat(x[..., None], l, axis=-1)
    x = mx.tril(x, -1)
    x_segsum = mx.cumsum(x, axis=-2)
    if mask is not None:
        x_segsum = mx.where(
            mask[..., None, :] * mask[..., None], x_segsum, -float("inf")
        )
    return x_segsum


def ssm_attn(
    x: mx.array,
    A_log: mx.array,
    B: mx.array,
    C: mx.array,
    D: mx.array,
    dt: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
    time_step_limit: Tuple[float, float] = (0.001, 100.0),
    mask: Optional[mx.array] = None,
    lengths: Optional[mx.array] = None,
    step: int = 256,
) -> Tuple[mx.array, mx.array]:
    """SSD-SSM forward pass.

    Args:
        x: Input of shape (batch_size, seq_len, num_heads, head_dim).
        dt: Time deltas of shape (seq_len, num_heads,).
        A_log: State transition of shape (num_heads,).
        B: Input mixing of shape (batch_size, seq_len, num_groups, n).
        C: Output mixing of shape (batch_size, seq_len, num_groups, n).
        D: Residual connection.
        dt_bias: Bias for time deltas of shape (num_heads,).
        time_step_limit: Minimum and maximum value for time deltas.
        mask: Optional multiplicative mask.
        lengths: Optional lenghts of sequences, assumed to be the full length if unspecified.
        step: Step size for processing x.

    Code modified from
    https://github.com/cartesia-ai/edge/blob/main/cartesia-mlx/cartesia_mlx/layers/ssd/ops.py

    """
    b, l, h, dh = x.shape
    _, _, g, d = B.shape

    dt = compute_dt(dt, dt_bias, time_step_limit)
    repeats = h // g
    A = -mx.exp(A_log).astype(dt.dtype)
    dtA = dt * A.reshape(1, 1, -1)
    if mask is not None:
        dtA = dtA * mask[..., None]
    dtx = dt.reshape(b, l, h, 1) * x

    def _step(dtx, dtA, B, C, state, mask):
        s = dtx.shape[1]
        B = mx.transpose(B, (0, 2, 3, 1))

        CB = mx.swapaxes(C, 1, 2) @ B
        CB = mx.repeat(CB, repeats, axis=1)

        decay = mx.exp(segsum(dtA.swapaxes(1, 2), mask=mask))

        surrogate_attention_matrix = mx.tril(CB * decay, 0)

        y = surrogate_attention_matrix @ dtx.swapaxes(1, 2)
        y = mx.swapaxes(y, 1, 2)

        if lengths is not None:
            pos = mx.maximum(mx.minimum(lengths, step) - 1, 0)
            pos = mx.expand_dims(pos, (1, 2, 3))
            decay = mx.take_along_axis(decay, pos, axis=2)
        else:
            decay = decay[:, :, -1:, :]

        decay = decay.transpose(0, 3, 1, 2)
        B = mx.repeat(B, h // g, axis=1).swapaxes(2, 3)
        dtxdecay = dtx * decay
        dtxdecay = dtxdecay.swapaxes(1, 2).swapaxes(2, 3)

        next_state = dtxdecay @ B

        if state is not None:
            exp_dtA_cumsum = mx.exp(mx.cumsum(dtA, axis=-2))
            next_state += exp_dtA_cumsum[:, -1, :, None, None] * state
            C = C.reshape(b, s, g, 1, d, 1)
            y_prev = (
                (state.reshape((b, 1, g, repeats, dh, d)) @ C).squeeze(-1).flatten(2, 3)
            )
            y += exp_dtA_cumsum[..., None] * y_prev
        if lengths is not None and state is not None:
            next_state = mx.where(
                mx.expand_dims(lengths < 0, (1, 2, 3)), state, next_state
            )

        return y.astype(x.dtype), next_state

    ys = []
    for i in range(0, l, step):
        y, state = _step(
            dtx[:, i : i + step],
            dtA[:, i : i + step],
            B[:, i : i + step],
            C[:, i : i + step],
            state,
            None if mask is None else mask[..., i : i + step],
        )
        if lengths is not None:
            lengths = lengths - step
        ys.append(y)
    y = mx.concatenate(ys, axis=1) + x * D.reshape(1, 1, h, 1)
    return y, state


def ssm_update(
    hidden_states: mx.array,
    A_log: mx.array,
    B: mx.array,
    C: mx.array,
    D: mx.array,
    dt: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
    time_step_limit: Tuple[float, float] = (0.001, 100.0),
    mask: Optional[mx.array] = None,
    lengths: Optional[mx.array] = None,
):
    seq_len = hidden_states.shape[1]
    if (
        seq_len > 1
        or state is None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return ssm_attn(
            hidden_states,
            A_log,
            B,
            C,
            D,
            dt,
            dt_bias,
            state,
            time_step_limit,
            mask=mask,
            lengths=lengths,
        )
    else:
        return ssm_update_kernel(
            hidden_states,
            A_log,
            B,
            C,
            D,
            compute_dt(dt, dt_bias, time_step_limit),
            state,
        )


def create_ssm_mask(h, cache=None):
    if cache and hasattr(cache, "make_mask"):
        return cache.make_mask(h.shape[1])
    return None
