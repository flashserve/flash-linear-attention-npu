# SPDX-License-Identifier: BSD-3-Clause
"""Independent CPU FP64 token recurrence for the GDN2 v1.2 forward contract."""
from __future__ import annotations

import math

import torch


_MAIN_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_NORM_EPS = 1e-6


def _require_tensor(name, value, shape, dtypes):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU tensor in the reference")
    if tuple(value.shape) != tuple(shape) or value.dtype not in dtypes:
        raise ValueError(f"{name} has invalid shape {tuple(value.shape)} or dtype {value.dtype}")


def _finite_scalar(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar, got {value!r}")


def _sequence_ranges(batch, capacity, cu_seqlens, cu_seqlens_cpu):
    if cu_seqlens is None:
        if cu_seqlens_cpu is not None:
            raise ValueError("cu_seqlens_cpu requires cu_seqlens")
        return False, [(b, 0, capacity) for b in range(batch)]
    if batch != 1:
        raise ValueError(f"packed BSND requires B=1, got {batch}")
    if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1:
        raise ValueError("cu_seqlens must be a 1D int64 tensor")
    _require_tensor("cu_seqlens", cu_seqlens, cu_seqlens.shape, (torch.int64,))
    bounds = cu_seqlens.tolist()
    if (len(bounds) < 2 or bounds[0] != 0 or bounds[-1] > capacity
            or any(a > b for a, b in zip(bounds, bounds[1:]))):
        raise ValueError(f"invalid cu_seqlens {bounds!r} for capacity {capacity}")
    if cu_seqlens_cpu is not None:
        _require_tensor("cu_seqlens_cpu", cu_seqlens_cpu, cu_seqlens.shape, (torch.int64,))
        if not torch.equal(cu_seqlens_cpu, cu_seqlens):
            raise ValueError("cu_seqlens_cpu and cu_seqlens must match")
    return True, [(0, start, end) for start, end in zip(bounds, bounds[1:])]


def _calculate(
    q, k, v, g, b_gate, w_gate, metadata=None, initial_state=None,
    A_log=None, dt_bias=None, cu_seqlens=None, cu_seqlens_cpu=None,
    seqused=None, *, scale=None, output_final_state=False,
    return_intermediate_states=False, use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False, use_bw_sigmoid_in_kernel=False,
    allow_neg_eigval=False, disable_recompute=False, lower_bound=None,
    layout="BSND", chunk_size=64, safe_gate=False, state_v_first=False,
):
    """Return the three output slots before public output rounding."""
    if metadata is not None or seqused is not None:
        raise ValueError("metadata and seqused must both be None")
    if layout != "BSND" or type(chunk_size) is not int or chunk_size not in (32, 64):
        raise ValueError(f"invalid layout {layout!r} or chunk_size {chunk_size!r}")
    flags = {
        "output_final_state": output_final_state,
        "return_intermediate_states": return_intermediate_states,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
        "use_gate_in_kernel": use_gate_in_kernel,
        "use_bw_sigmoid_in_kernel": use_bw_sigmoid_in_kernel,
        "allow_neg_eigval": allow_neg_eigval,
        "disable_recompute": disable_recompute,
        "safe_gate": safe_gate,
        "state_v_first": state_v_first,
    }
    for name, enabled in flags.items():
        if type(enabled) is not bool:
            raise ValueError(f"{name} must be bool, got {enabled!r}")
    if return_intermediate_states and (disable_recompute or not torch.is_inference_mode_enabled()):
        raise ValueError("return_intermediate_states requires inference_mode and disable_recompute=False")
    if not isinstance(q, torch.Tensor) or q.ndim != 4:
        raise ValueError("q must have four BSND dimensions")
    batch, capacity, heads, key_width = q.shape
    if not isinstance(v, torch.Tensor) or v.ndim != 4:
        raise ValueError("v must have four BSND dimensions")
    value_width = v.shape[-1]
    if not 0 < key_width <= 256 or min(batch, heads, value_width) <= 0:
        raise ValueError(f"invalid B/H/K/V {batch}/{heads}/{key_width}/{value_width}")
    _require_tensor("q", q, q.shape, _MAIN_DTYPES)
    for name, tensor in (("k", k), ("b_gate", b_gate)):
        _require_tensor(name, tensor, q.shape, (q.dtype,))
    for name, tensor in (("v", v), ("w_gate", w_gate)):
        _require_tensor(name, tensor, (batch, capacity, heads, value_width), (q.dtype,))
    _require_tensor("g", g, q.shape, (q.dtype, torch.float32))
    packed, sequences = _sequence_ranges(batch, capacity, cu_seqlens, cu_seqlens_cpu)
    state_dims = (value_width, key_width) if state_v_first else (key_width, value_width)
    if initial_state is not None:
        _require_tensor("initial_state", initial_state, (len(sequences), heads, *state_dims), (torch.float32,))
    if scale is None:
        scale = key_width ** -0.5
    _finite_scalar("scale", scale)
    if lower_bound is not None:
        _finite_scalar("lower_bound", lower_bound)
    if not use_gate_in_kernel and (A_log is not None or dt_bias is not None):
        raise ValueError("A_log and dt_bias require use_gate_in_kernel=True")
    if use_gate_in_kernel and lower_bound is None and A_log is None:
        raise ValueError("unbounded raw gate requires A_log")
    if use_gate_in_kernel and safe_gate and (lower_bound is None or not -5 <= lower_bound < 0):
        raise ValueError(f"safe raw gate requires lower_bound in [-5, 0), got {lower_bound!r}")
    if A_log is not None:
        _require_tensor("A_log", A_log, (heads,), (torch.float32,))
    if dt_bias is not None:
        _require_tensor("dt_bias", dt_bias, (heads * key_width,), (torch.float32,))

    log_alpha = A_log.to(torch.float64).view(heads, 1) if A_log is not None else 0.0
    bias = dt_bias.to(torch.float64).view(heads, key_width) if dt_bias is not None else 0.0
    out = torch.zeros(v.shape, dtype=torch.float64)
    final_states = []
    chunk_states = []
    for n, (batch_idx, start, end) in enumerate(sequences):
        if initial_state is None:
            state = torch.zeros((heads, key_width, value_width), dtype=torch.float64)
        else:
            state = initial_state[n].to(torch.float64)
            if state_v_first:
                state = state.transpose(-1, -2)
        sequence_chunks = []
        for chunk_start in range(start, end, chunk_size):
            if return_intermediate_states:
                sequence_chunks.append(state)
            rows = slice(chunk_start, min(chunk_start + chunk_size, end))
            qc, kc, vc, gc, bc, wc = (
                x[batch_idx, rows].to(torch.float64) for x in (q, k, v, g, b_gate, w_gate)
            )
            if use_qk_l2norm_in_kernel:
                qc = qc * torch.rsqrt(qc.square().sum(-1, keepdim=True) + _NORM_EPS)
                kc = kc * torch.rsqrt(kc.square().sum(-1, keepdim=True) + _NORM_EPS)
            if use_gate_in_kernel:
                x = gc + bias
                if lower_bound is None:
                    log_softplus = torch.logaddexp(x, x.new_zeros(())).log()
                    # Below -40 the correction to log(softplus(x)) is below FP64 precision.
                    log_softplus = torch.where(x < -40, x, log_softplus)
                    gc = -(log_alpha + log_softplus).exp()
                else:
                    # Combine exponents before multiplying, including exact zero logits.
                    magnitude = (log_alpha + x.abs().log()).exp()
                    gc = lower_bound * torch.copysign(magnitude, x).sigmoid()
            if use_bw_sigmoid_in_kernel:
                bc = bc.sigmoid() * (2 if allow_neg_eigval else 1)
                wc = wc.sigmoid()

            for offset, (qi, ki, vi, gi, bi, wi) in enumerate(zip(qc, kc, vc, gc, bc, wc)):
                decayed = state * gi.exp().unsqueeze(-1)
                erased = torch.bmm((bi * ki).unsqueeze(1), decayed).squeeze(1)
                state = decayed + ki.unsqueeze(-1) * (wi * vi - erased).unsqueeze(-2)
                out[batch_idx, chunk_start + offset] = scale * torch.bmm(qi.unsqueeze(1), state).squeeze(1)
        if output_final_state:
            final_states.append(state)
        if return_intermediate_states:
            if packed:
                chunk_states.extend(sequence_chunks)
            else:
                chunk_states.append(sequence_chunks)

    final = torch.stack(final_states) if output_final_state else None
    chunks = None
    if return_intermediate_states:
        if packed and chunk_states:
            chunks = torch.stack(chunk_states).unsqueeze(0)
        elif not packed and chunk_states[0]:
            chunks = torch.stack([torch.stack(states) for states in chunk_states])
        else:
            chunks = out.new_empty(((1 if packed else batch), 0, heads, key_width, value_width))
    if state_v_first:
        final = final.transpose(-1, -2).contiguous() if final is not None else None
        chunks = chunks.transpose(-1, -2).contiguous() if chunks is not None else None
    return out, final, chunks


def reference_fp64(*args, **kwargs):
    """Unrounded CPU golden for CT dual and single comparisons."""
    return _calculate(*args, **kwargs)


def reference(q, k, v, g, b_gate, w_gate, *args, **kwargs):
    """CPU golden with the public return dtypes."""
    out, final, chunks = _calculate(q, k, v, g, b_gate, w_gate, *args, **kwargs)
    return (
        out.to(v.dtype),
        final.to(torch.float32) if final is not None else None,
        chunks.to(k.dtype) if chunks is not None else None,
    )
