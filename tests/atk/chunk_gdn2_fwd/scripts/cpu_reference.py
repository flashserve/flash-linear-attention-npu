"""Independent CPU mathematics for GDN2; never dispatches an NPU operator.

The chunk and token implementations share input validation, but compute the
state updates independently. Neither emulates low precision Cube rounding.
This is a candidate golden pending fixed-FLA alignment and range acceptance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Prepared:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    b: torch.Tensor
    write: torch.Tensor
    state: torch.Tensor
    sequences: list[tuple[int, int, int]]
    packed: bool
    capacity: int


def _cpu(x, name):
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU tensor")
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError(f"{name} must contain finite floating point values")
    return x.to(torch.float64)


def _indices(value, name):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.dtype != torch.int64 or value.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional CPU int64 tensor")
        return value.tolist()
    if not isinstance(value, (tuple, list)) or any(type(i) is not int for i in value):
        raise ValueError(f"{name} must be a list/tuple of integers")
    return list(value)


def prepare_inputs(q, k, v, g, b_gate, w_gate, *, layout="BSND",
                   cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, initial_state=None,
                   state_v_first=False, use_qk_l2norm_in_kernel=False,
                   epsilon=1e-6, use_gate_in_kernel=False, safe_gate=False,
                   lower_bound=None, A_log=None, dt_bias=None, chunk_size=64,
                   use_exp2=True, upstream_gate=False):
    """Normalize qkv independently of cu-selected BSND/TND gate tensors.

    Arbitrary K/V and float64 are accepted for small mathematical checks;
    this does not expand the intended NPU support matrix. upstream_gate selects
    the extended gate contract, including the KDA safe-gate default. The
    default replays the older KDA-style cases.
    """
    if chunk_size != 64:
        raise ValueError("chunk_size must be 64")
    if layout not in {"BSND", "BNSD", "TND", "NTD"}:
        raise ValueError("layout must be BSND, BNSD, TND, or NTD")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    packed = layout in {"TND", "NTD"}

    def qkv(x, name):
        if not isinstance(x, torch.Tensor) or x.ndim != (3 if packed else 4):
            raise ValueError(f"{name} rank does not match layout")
        if layout == "BNSD":
            x = x.transpose(1, 2)
        elif layout == "NTD":
            x = x.transpose(0, 1)
        return x.unsqueeze(0) if packed else x

    q, k, v = qkv(q, "q"), qkv(k, "k"), qkv(v, "v")
    B, S, HK, K = q.shape
    if min(B, HK, K) <= 0 or q.shape != k.shape or v.shape[:2] != (B, S):
        raise ValueError("q/k/v shapes are incompatible or empty")
    HV, V = v.shape[2:]
    if HV <= 0 or V <= 0 or HV % HK:
        raise ValueError("value heads must be a positive multiple of q/k heads")
    cu = None if cu_seqlens is None else _indices(cu_seqlens, "cu_seqlens")
    if cu_seqlens_cpu is not None:
        if cu is None or _indices(cu_seqlens_cpu, "cu_seqlens_cpu") != cu:
            raise ValueError("cu_seqlens_cpu must mirror cu_seqlens")
    if cu is not None:
        if B != 1 or len(cu) < 2 or cu[0] != 0 or not 0 <= cu[-1] <= S:
            raise ValueError("cu_seqlens requires B=1 and 0 <= last offset <= capacity")
        if any(a > b for a, b in zip(cu, cu[1:])):
            raise ValueError("cu_seqlens must be nondecreasing")
        sequences = [(0, a, b) for a, b in zip(cu, cu[1:])]
    else:
        if S == 0:
            raise ValueError("dense input must have at least one token")
        sequences = [(batch, 0, S) for batch in range(B)]
    valid = S if cu is None else cu[-1]
    q, k, v = (_cpu(t[:, :valid], name) for t, name in zip((q, k, v), ("q", "k", "v")))
    canonical = [i for seq, (_, a, b) in enumerate(sequences)
                 for c in range((b - a + 63) // 64) for i in (seq, c)]
    if chunk_indices is not None:
        if cu is None or _indices(chunk_indices, "chunk_indices") != canonical:
            raise ValueError("chunk_indices must be canonical and requires cu_seqlens")

    def gate(x, D, name):
        expected = (S, HV, D) if cu is not None else (B, S, HV, D)
        if not isinstance(x, torch.Tensor) or tuple(x.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}")
        if cu is not None:
            x = x.unsqueeze(0)
        return _cpu(x[:, :valid], name)

    g, b, write = gate(g, K, "g"), gate(b_gate, K, "b_gate"), gate(w_gate, V, "w_gate")
    if use_qk_l2norm_in_kernel:
        q = q * (q.square().sum(-1, keepdim=True) + epsilon).rsqrt()
        k = k * (k.square().sum(-1, keepdim=True) + epsilon).rsqrt()
    if use_gate_in_kernel:
        if safe_gate:
            bound = -5.0 if lower_bound is None else lower_bound
        else:
            bound = lower_bound if upstream_gate else None
        if bound is not None:
            bound = float(bound)
            if not math.isfinite(bound) or (safe_gate and not -5 <= bound < 0):
                raise ValueError("invalid raw gate lower_bound")
        if A_log is None:
            if not upstream_gate or bound is None:
                raise ValueError("A_log is required for this raw gate activation")
            eig = 1.0
        else:
            eig = _cpu(A_log, "A_log")
            if eig.shape != (HV,):
                raise ValueError("A_log must have shape [HV]")
            eig = eig.exp().reshape(1, 1, HV, 1)
        raw = g
        if dt_bias is not None:
            bias = _cpu(dt_bias, "dt_bias")
            if bias.shape != (HV * K,):
                raise ValueError("dt_bias must have shape [HV*K]")
            raw = raw + bias.reshape(1, 1, HV, K)
        g = -eig * F.softplus(raw) if bound is None else bound * torch.sigmoid(eig * raw)
    # KDA's Host checks/uses these options only inside useGateInKernel.
    # In the preactivated path they must not change g or force raw-g activation.
    expected_state = (len(sequences), HV, V, K) if state_v_first else (len(sequences), HV, K, V)
    if initial_state is None:
        state = torch.zeros(len(sequences), HV, K, V, dtype=torch.float64)
    else:
        state = _cpu(initial_state, "initial_state")
        if tuple(state.shape) != expected_state:
            raise ValueError(f"initial_state must have shape {expected_state}")
        if state_v_first:
            state = state.transpose(-1, -2)
        state = state.clone()
    group = HV // HK
    return Prepared(q.repeat_interleave(group, 2), k.repeat_interleave(group, 2),
                    v, g, b, write, state, sequences, packed, S)


def recurrent_reference(q, k, v, g, b_gate, w_gate, *, scale=None, **kwargs):
    """Return unrounded float64 output and final state, using token recurrence."""
    x = prepare_inputs(q, k, v, g, b_gate, w_gate, **kwargs)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    B, _, H, V = x.v.shape
    out = torch.zeros(B, x.capacity, H, V, dtype=torch.float64)
    states = x.state.clone()
    for seq, (batch, start, end) in enumerate(x.sequences):
        state = states[seq].clone()
        for t in range(start, end):
            decay = state * x.g[batch, t].exp().unsqueeze(-1)
            erased = torch.einsum("hk,hkv->hv", x.b[batch, t] * x.k[batch, t], decay)
            delta = x.write[batch, t] * x.v[batch, t] - erased
            state = decay + x.k[batch, t].unsqueeze(-1) * delta.unsqueeze(-2)
            out[batch, t] = torch.einsum("hk,hkv->hv", x.q[batch, t] * scale, state)
        states[seq] = state
    if kwargs.get("state_v_first", False):
        states = states.transpose(-1, -2).contiguous()
    return out.squeeze(0) if x.packed else out, states


def chunk_reference(q, k, v, g, b_gate, w_gate, *, scale=None, **kwargs):
    """Unrounded float64 WY reference, with all twelve mathematical outputs.

    Padding columns and token rows are zero for reproducible reference files.
    Compare only valid token rows. gk defaults to base-2 chunk-local cumsum.
    The last slot forwards the caller's initial_state without modifying it.
    Output-export flags are deliberately handled by the later public adapter.
    """
    x = prepare_inputs(q, k, v, g, b_gate, w_gate, **kwargs)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    B, _, H, K = x.q.shape
    S = x.capacity
    V = x.v.shape[-1]
    out = torch.zeros(B, S, H, V, dtype=torch.float64)
    init = torch.zeros if x.v.shape[1] < S else torch.empty
    gk, w, qg, kg = (init(B, H, S, K, dtype=torch.float64) for _ in range(4))
    u, vn = (init(B, H, S, V, dtype=torch.float64) for _ in range(2))
    aqk, akk = (torch.zeros(B, H, S, 64, dtype=torch.float64) for _ in range(2))
    chunks = (S + 63) // 64 if kwargs.get("cu_seqlens") is None else sum(
        (end - start + 63) // 64 for _, start, end in x.sequences)
    h = torch.zeros(B, chunks, H, K, V, dtype=torch.float64)
    states = x.state.clone()
    global_chunk = 0
    for seq, (batch, begin, end) in enumerate(x.sequences):
        for local_chunk, start in enumerate(range(begin, end, 64)):
            stop = min(start + 64, end)
            m = stop - start
            Q, Key, Val, G, Erase, Write = (
                t[batch, start:stop].transpose(0, 1)
                for t in (x.q, x.k, x.v, x.g, x.b, x.write))
            cumulative = G.cumsum(1)
            causal = torch.ones(m, m, dtype=torch.bool).tril()
            diff = cumulative[:, :, None] - cumulative[:, None, :]
            diff = diff.masked_fill(~causal[None, :, :, None], 0)
            decay = diff.exp()
            score = ((Q[:, :, None] * Key[:, None, :]) * decay).sum(-1) * scale
            score = score.masked_fill(~causal, 0)
            L = (((Erase * Key)[:, :, None] * Key[:, None, :]) * decay).sum(-1)
            L = L.tril(-1)
            eye = torch.eye(m, dtype=torch.float64).expand(H, -1, -1)
            A = torch.linalg.solve_triangular(eye + L, eye, upper=False, unitriangular=True)
            W = A @ (Erase * Key * cumulative.exp())
            U = A @ (Write * Val)
            Qg = Q * cumulative.exp()
            Kg = Key * (cumulative[:, -1:] - cumulative).exp()
            previous = states[seq].clone()
            delta = U - W @ previous
            out[batch, start:stop] = (scale * Qg @ previous + score @ delta).transpose(0, 1)
            states[seq] = cumulative[:, -1].exp().unsqueeze(-1) * previous + Kg.transpose(1, 2) @ delta
            gk[batch, :, start:stop] = cumulative / (math.log(2) if kwargs.get("use_exp2", True) else 1)
            for dst, src in ((w, W), (u, U), (qg, Qg), (kg, Kg), (vn, delta)):
                dst[batch, :, start:stop] = src
            aqk[batch, :, start:stop, :m] = score
            akk[batch, :, start:stop, :m] = A
            h[batch, global_chunk if kwargs.get("cu_seqlens") is not None else local_chunk] = previous
            global_chunk += 1
    if kwargs.get("state_v_first", False):
        states = states.transpose(-1, -2).contiguous()
        h = h.transpose(-1, -2).contiguous()
    if x.packed:
        out, gk, aqk, akk, w, u, qg, kg, vn, h = (
            t.squeeze(0) for t in (out, gk, aqk, akk, w, u, qg, kg, vn, h))
    return out, states, gk, aqk, akk, w, u, qg, kg, vn, h, kwargs.get("initial_state")
