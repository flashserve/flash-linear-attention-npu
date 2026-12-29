# SPDX-License-Identifier: BSD-3-Clause
"""Independent CPU oracle for the public FlashGdnFwd tuple, not a kernel emulation."""

import math
import operator

import torch
import torch.nn.functional as F


SLOTS = ("o", "ht", "g_cumsum", "A", "beta_eff", "h", "q_hat", "k_hat", "q_rstd", "k_rstd")


def _normalize(x):
    rstd = torch.rsqrt(x.double().square().sum(-1) + 1e-6)
    # The normalized Q/K consumed by the recurrence are public BF16 values.
    return (x.double() * rstd.unsqueeze(-1)).to(x.dtype), rstd.transpose(1, 2).float().contiguous()


def _inverse(key, prefix, beta):
    """Solve (I + L) A = I for one real chunk, batched over value heads."""
    dot = key @ key.transpose(-1, -2)
    diff = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
    lower = torch.tril(dot * torch.exp(torch.tril(diff, -1)) * beta.unsqueeze(-1), -1)
    eye = torch.eye(key.size(1), dtype=key.dtype).expand_as(lower)
    return torch.linalg.solve_triangular(lower, eye, upper=False, unitriangular=True)


def flashgdn_cpu(q, k, v, g, beta, *, cu_seqlens=None, chunk_indices=None, initial_state=None, scale=None,
                 layout="BNSD", chunk_size=32, use_exp2=False, use_qk_l2norm_in_kernel=False,
                 use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                 disable_recompute=True, return_intermediate_states=False, state_v_first=False,
                 a_log=None, dt_bias=None, output_final_state=False):
    """Compute O/HT by FP64 token recurrence, independently of the chunk-wise A solve."""
    for x in (q, k, v, g, beta, initial_state, a_log, dt_bias, cu_seqlens, chunk_indices):
        if isinstance(x, torch.Tensor) and x.device.type != "cpu":
            raise ValueError("flashgdn_cpu only accepts CPU tensors")
    if use_exp2 or chunk_size != 32:
        raise ValueError("use_exp2 must be false and chunk_size must be 32")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if (a_log is not None) != use_gate_in_kernel or (dt_bias is not None and not use_gate_in_kernel):
        raise ValueError("gate requires a_log and accepts optional dt_bias; neither is valid otherwise")

    if scale is not None and (not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max):
        raise ValueError("scale must be finite and representable as FP32")
    packed = cu_seqlens is not None
    if chunk_indices is not None and not packed:
        raise ValueError("chunk_indices requires cu_seqlens")
    if layout is None:
        layout = "TND" if packed else "BSND"
    compact = packed and q.ndim == 3
    allowed = ("BNSD", "BSND")
    if packed:
        allowed = ("TND", "NTD") if compact else (*allowed, "TND", "NTD")
    if layout not in allowed or (packed and not compact and (q.ndim != 4 or q.shape[0] != 1)):
        raise ValueError("layout or batch disagrees with cu_seqlens")
    if compact:
        q, k, v, g, beta = (x.unsqueeze(0) for x in (q, k, v, g, beta))
    head_first = layout in ("BNSD", "NTD")
    if head_first:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    batch, tokens, hk, dim = q.shape
    hv = v.size(2)
    if (dim != 128 or min(batch, tokens, hk, hv) < 1 or k.shape != q.shape or hv % hk
            or v.shape != (batch, tokens, hv, 128)
            or g.shape != (batch, tokens, hv) or beta.shape != g.shape):
        raise ValueError("invalid FlashGdnFwd geometry")
    if use_gate_in_kernel and (a_log.shape != (hv,) or (dt_bias is not None and dt_bias.shape != (hv,))):
        raise ValueError("gate parameters must have shape [Hv]")
    if packed:
        def integers(data):
            if torch.is_tensor(data) and (data.ndim != 1 or data.dtype != torch.int64):
                raise ValueError("expected a flat int64 array")
            if any(isinstance(x, bool) for x in data):
                raise ValueError("booleans are not indices")
            try:
                return [operator.index(x) for x in data]
            except TypeError as exc:
                raise ValueError("expected integer metadata") from exc

        cu = integers(cu_seqlens)
        if len(cu) < 2 or cu[0] != 0 or cu[-1] != tokens or any(a > b for a, b in zip(cu, cu[1:])):
            raise ValueError("invalid cu_seqlens")
        segments = [(0, start, end) for start, end in zip(cu, cu[1:])]
        if chunk_indices is not None:
            expected = [value for seq, (_, start, end) in enumerate(segments)
                        for block, _ in enumerate(range(start, end, chunk_size)) for value in (seq, block)]
            if integers(chunk_indices) != expected:
                raise ValueError("chunk_indices does not match segment boundaries")
    else:
        segments = [(b, 0, tokens) for b in range(batch)]

    q_rstd = k_rstd = None
    if use_qk_l2norm_in_kernel:
        q, q_rstd = _normalize(q)
        k, k_rstd = _normalize(k)
    gate, weight = g.double(), beta.double()
    if use_gate_in_kernel:
        if dt_bias is not None:
            gate = gate + dt_bias.double()
        gate = -a_log.double().exp() * F.softplus(gate)
    if use_beta_sigmoid_in_kernel:
        weight = weight.sigmoid() * (2 if allow_neg_eigval else 1)
    scale = dim ** -0.5 if scale is None else scale
    state_dtype = torch.float32 if initial_state is None else initial_state.dtype
    state_shape = (len(segments), hv, dim, dim)
    if initial_state is not None and initial_state.shape != state_shape:
        raise ValueError("invalid initial_state shape")
    ht = torch.empty(state_shape, dtype=state_dtype) if output_final_state else None
    o = torch.empty(v.shape, dtype=v.dtype)
    gc = torch.empty(g.shape, dtype=torch.float32) if disable_recompute else None
    a = torch.zeros(batch, hv, tokens, chunk_size, dtype=q.dtype) if disable_recompute else None
    blocks = sum((end - start + chunk_size - 1) // chunk_size for _, start, end in segments) // batch
    h = torch.empty(batch, blocks, hv, dim, dim, dtype=q.dtype) if return_intermediate_states else None
    head = torch.arange(hv) // (hv // hk)
    block = 0
    for seq, (b, start, end) in enumerate(segments):
        if not packed:
            block = 0
        state = torch.zeros(hv, dim, dim, dtype=torch.float64) if initial_state is None else initial_state[seq].double()
        if state_v_first:
            state = state.transpose(-1, -2)
        for left in range(start, end, chunk_size):
            right = min(end, left + chunk_size)
            if h is not None:
                h[b, block] = state.transpose(-1, -2) if state_v_first else state
            block += 1
            if disable_recompute:
                prefix = gate[b, left:right].cumsum(0)
                gc[b, left:right] = prefix
                keys = k[b, left:right].transpose(0, 1)[head].double()
                a[b, :, left:right, :right - left] = _inverse(keys, prefix.T, weight[b, left:right].T)
            for t in range(left, right):
                key = k[b, t, head].double()
                state = state * gate[b, t, :, None, None].exp()
                residual = v[b, t].double() - (key.unsqueeze(1) @ state).squeeze(1)
                delta = weight[b, t, :, None] * residual
                state = state + key.unsqueeze(2) * delta.unsqueeze(1)
                o[b, t] = (q[b, t, head].double().unsqueeze(1) @ state).squeeze(1) * scale
        if ht is not None:
            ht[seq] = state.transpose(-1, -2) if state_v_first else state

    if compact:
        o = o.squeeze(0)
    if head_first:
        q, k = q.transpose(1, 2), k.transpose(1, 2)
    saved = (q, k, q_rstd, k_rstd) if disable_recompute else (None,) * 4
    return o, ht, gc, a, weight.float() if use_beta_sigmoid_in_kernel else None, h, *saved
