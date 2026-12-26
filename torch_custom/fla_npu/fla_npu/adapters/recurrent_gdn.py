"""Minimal fla-org adapter for Ascend C Recurrent GDN.

This adapter preserves the public contracts of
``fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule`` and
``fla.ops.gated_delta_rule.fused_recurrent.fused_recurrent_gated_delta_rule_fwd``.

Supported A2/A3 calls (D=128, BF16 q/k/v, no gk/gv, native ABI satisfied) route
to ``fla_npu.ops.ascendc.npu_recurrent_gated_delta_rule``. All other upstream
calls fall back losslessly to the original ``fla-org`` implementation without
dtype downgrades or recursion.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import warnings
from typing import Any, Callable, Dict, Optional, Tuple

_REQUIRED_DIM = 128
_ARCH22_PREFIXES = ("Ascend910B", "Ascend910C", "Ascend910_93")
_ACL_FORMAT_FRACTAL_NZ = 29

_ORIGINALS: Dict[Tuple[str, str], Callable[..., Any]] = {}
_ROUTE_OBSERVER: Optional[Callable[[Dict[str, Any]], None]] = None
_LAST_ROUTE_EVENT: Optional[Dict[str, Any]] = None


def _load_npu_recurrent_gated_delta_rule():
    from fla_npu.ops.ascendc import npu_recurrent_gated_delta_rule

    return npu_recurrent_gated_delta_rule


def set_route_observer(observer: Optional[Callable[[Dict[str, Any]], None]]) -> None:
    """Register an optional callback receiving route metadata for each call."""
    global _ROUTE_OBSERVER
    _ROUTE_OBSERVER = observer


def get_last_route_event() -> Optional[Dict[str, Any]]:
    """Return the most recent routing decision metadata, if any."""
    return None if _LAST_ROUTE_EVENT is None else dict(_LAST_ROUTE_EVENT)


def _record_route(
    *,
    route: str,
    reason: str,
    q: Any,
    state_v_first: bool,
    cu_seqlens: Any,
    output_final_state: bool,
    inplace_final_state: bool,
    empty_short_circuit: bool = False,
) -> None:
    global _LAST_ROUTE_EVENT
    dtype_str = str(getattr(q, "dtype", "unknown"))
    dim = int(q.shape[-1]) if hasattr(q, "shape") and len(q.shape) > 0 else -1
    event = {
        "route": route,
        "reason": reason,
        "dtype": dtype_str,
        "D": dim,
        "state_v_first": bool(state_v_first),
        "varlen": cu_seqlens is not None,
        "output_final_state": bool(output_final_state),
        "inplace_final_state": bool(inplace_final_state),
        "empty_short_circuit": bool(empty_short_circuit),
    }
    _LAST_ROUTE_EVENT = event
    if _ROUTE_OBSERVER is not None:
        _ROUTE_OBSERVER(dict(event))
    if os.environ.get("FLA_NPU_RECURRENT_GDN_ROUTE_LOG") == "1":
        print(f"[fla-npu][recurrent_gdn] {json.dumps(event, sort_keys=True)}", file=sys.stderr, flush=True)


def _tensor_byte_span(tensor) -> Optional[Tuple[int, int]]:
    if tensor is None or tensor.numel() == 0:
        return None
    elem_bytes = tensor.element_size()
    base = int(tensor.data_ptr())
    min_rel = 0
    max_rel = 0
    for dim, stride in zip(tensor.shape, tensor.stride()):
        span = (int(dim) - 1) * int(stride)
        if span < 0:
            min_rel += span
        else:
            max_rel += span
    return base + min_rel * elem_bytes, base + (max_rel + 1) * elem_bytes


def _tensors_overlap(lhs, rhs) -> bool:
    if lhs is None or rhs is None or lhs.device != rhs.device:
        return False
    lhs_span = _tensor_byte_span(lhs)
    rhs_span = _tensor_byte_span(rhs)
    if lhs_span is None or rhs_span is None:
        return False
    return lhs_span[0] < rhs_span[1] and rhs_span[0] < lhs_span[1]


def _is_arch22_npu_device(device) -> bool:
    import torch

    if device is None or getattr(device, "type", None) != "npu":
        return False
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        index = device.index if device.index is not None else npu.current_device()
        name = str(npu.get_device_name(index))
    except Exception:
        return False
    return name.startswith(_ARCH22_PREFIXES)


def _is_fractal_nz(tensor) -> bool:
    if tensor is None:
        return False
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(tensor)) == _ACL_FORMAT_FRACTAL_NZ
    except Exception:
        return False


def _has_internal_state_overlap(tensor) -> bool:
    """Return True if a 4D state view has overlapping writable elements."""
    if tensor.is_contiguous():
        return False
    axes = [
        (int(stride), int(dim))
        for dim, stride in zip(tensor.shape, tensor.stride())
        if int(dim) > 1
    ]
    axes.sort()
    span = 1
    for stride, dim in axes:
        if stride < span:
            return True
        span += (dim - 1) * stride
    return False


def _parse_cu_seqlens(cu_seqlens, capacity: int) -> Optional[Tuple[int, list[int], int]]:
    if cu_seqlens is None:
        return None
    if cu_seqlens.ndim != 1 or int(cu_seqlens.numel()) < 2:
        return None
    cu_list = [int(item) for item in cu_seqlens.detach().cpu().tolist()]
    if cu_list[0] < 0 or cu_list[-1] > capacity:
        return None
    lengths: list[int] = []
    for prev, curr in zip(cu_list[:-1], cu_list[1:]):
        if curr < prev:
            return None
        lengths.append(curr - prev)
    return cu_list[0], lengths, cu_list[-1]


def _can_use_ascendc(
    *,
    q,
    k,
    v,
    g,
    gk,
    gv,
    beta,
    A_log,
    dt_bias,
    scale: float,
    initial_state,
    inplace_final_state: bool,
    state_v_first: bool,
    cu_seqlens,
    out,
) -> Tuple[bool, str, Optional[Tuple[int, list[int], int]]]:
    import torch

    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        return False, "non_tensor_qkv", None
    if not _is_arch22_npu_device(q.device):
        return False, "device_not_arch22", None
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False, "qkv_rank_not_4", None

    B, T, H, K = (int(x) for x in q.shape)
    if tuple(k.shape) != (B, T, H, K):
        return False, "k_shape_mismatch", None
    if int(v.shape[0]) != B or int(v.shape[1]) != T:
        return False, "v_shape_mismatch", None
    HV = int(v.shape[2])
    V = int(v.shape[3])

    if K != _REQUIRED_DIM or V != _REQUIRED_DIM:
        return False, f"dim_not_128:K={K},V={V}", None
    if B <= 0 or H <= 0 or HV <= 0:
        return False, "non_positive_dims", None
    if HV % H != 0 or (HV // H) > 16:
        return False, f"gva_ratio_unsupported:H={H},HV={HV}", None

    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False, f"qkv_dtype_unsupported:{q.dtype}/{k.dtype}/{v.dtype}", None
    if gk is not None or gv is not None:
        return False, "gk_or_gv_not_supported", None

    try:
        scale_f = float(scale)
    except Exception:
        return False, "scale_not_float", None
    if not math.isfinite(scale_f):
        return False, "scale_not_finite", None

    # All data tensors must live on q.device and not use FRACTAL_NZ.
    for name, tensor in (
        ("k", k),
        ("v", v),
        ("beta", beta),
        ("g", g),
        ("A_log", A_log),
        ("dt_bias", dt_bias),
        ("initial_state", initial_state),
        ("out", out),
    ):
        if tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor):
            return False, f"{name}_not_tensor", None
        if tensor.device != q.device:
            return False, f"{name}_device_mismatch", None
        if _is_fractal_nz(tensor):
            return False, f"{name}_fractal_nz", None

    if beta is None:
        return False, "beta_missing", None
    if beta.ndim != 3 or tuple(beta.shape) != (B, T, HV):
        return False, f"beta_shape_unsupported:{tuple(beta.shape)}", None
    if beta.dtype not in (torch.bfloat16, torch.float32):
        return False, f"beta_dtype_unsupported:{beta.dtype}", None

    if g is not None:
        if g.ndim != 3 or tuple(g.shape) != (B, T, HV):
            return False, f"g_shape_unsupported:{tuple(g.shape)}", None
        if g.dtype not in (torch.bfloat16, torch.float32):
            return False, f"g_dtype_unsupported:{g.dtype}", None

    use_gate_in_kernel = A_log is not None
    if use_gate_in_kernel:
        if g is None:
            return False, "use_gate_without_g", None
        if A_log.ndim != 1 or tuple(A_log.shape) != (HV,) or A_log.dtype != torch.float32:
            return False, f"A_log_unsupported:{tuple(A_log.shape)}/{A_log.dtype}", None
        if dt_bias is not None and (
            dt_bias.ndim != 1 or tuple(dt_bias.shape) != (HV,) or dt_bias.dtype != torch.float32
        ):
            return False, f"dt_bias_unsupported:{tuple(dt_bias.shape)}/{dt_bias.dtype}", None

    parsed_cu = None
    if cu_seqlens is not None:
        if B != 1:
            return False, "varlen_batch_not_1", None
        parsed_cu = _parse_cu_seqlens(cu_seqlens, T)
        if parsed_cu is None:
            return False, "cu_seqlens_invalid", None
        num_seqs = len(parsed_cu[1])
    else:
        num_seqs = B

    if out is not None or inplace_final_state:
        if torch.is_grad_enabled() and any(
            isinstance(t, torch.Tensor) and t.requires_grad
            for t in (q, k, v, g, gk, gv, beta, initial_state)
        ):
            return False, "grad_enabled_on_inplace_or_out", None

    if out is not None:
        if out.dtype != torch.bfloat16 or tuple(out.shape) != (B, T, HV, V) or not out.is_contiguous():
            return False, "out_abi_unsupported", None

    if inplace_final_state:
        if initial_state is None:
            return False, "inplace_without_initial_state", None
        if initial_state.requires_grad or not initial_state.is_contiguous():
            return False, "inplace_initial_state_abi_unsupported", None

    if initial_state is not None:
        if initial_state.ndim != 4 or tuple(initial_state.shape) != (num_seqs, HV, _REQUIRED_DIM, _REQUIRED_DIM):
            return False, f"initial_state_shape_unsupported:{tuple(initial_state.shape)}", None
        if initial_state.dtype not in (torch.bfloat16, torch.float32):
            return False, f"initial_state_dtype_unsupported:{initial_state.dtype}", None
        if state_v_first:
            # Native AscendC state ABI expects [Cstate, HV, V=128, K=128] with
            # positive strides, contiguous K axis (stride[3] == 1), row stride >= 128,
            # and non-overlapping writable elements.
            strides = initial_state.stride()
            if (
                any(int(s) <= 0 for s in strides)
                or int(strides[3]) != 1
                or int(strides[2]) < _REQUIRED_DIM
                or _has_internal_state_overlap(initial_state)
            ):
                return False, f"state_v_first_stride_abi_unsupported:{strides}", None
        if inplace_final_state:
            for other in (q, k, v, beta, g, A_log, dt_bias, out):
                if _tensors_overlap(initial_state, other):
                    return False, "initial_state_overlaps_io", None

    return True, "supported", parsed_cu


def _resolve_original_fwd() -> Callable[..., Any]:
    orig = _ORIGINALS.get(("fla.ops.gated_delta_rule.fused_recurrent", "fused_recurrent_gated_delta_rule_fwd"))
    if orig is not None:
        return orig
    mod = importlib.import_module("fla.ops.gated_delta_rule.fused_recurrent")
    candidate = getattr(mod, "fused_recurrent_gated_delta_rule_fwd")
    if candidate is fused_recurrent_gated_delta_rule_fwd:
        raise RuntimeError(
            "fla_npu recurrent_gdn adapter detected a recursive fallback to "
            "fused_recurrent_gated_delta_rule_fwd."
        )
    return candidate


def _call_original_fwd(
    *,
    q,
    k,
    v,
    g,
    gk,
    gv,
    beta,
    A_log,
    dt_bias,
    scale,
    initial_state,
    output_final_state: bool,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    state_v_first: bool,
    cu_seqlens,
    out,
    guard_contiguous: bool = False,
):
    import torch

    orig_fwd = _resolve_original_fwd()
    if guard_contiguous:
        def _c(x):
            return x.contiguous() if isinstance(x, torch.Tensor) else x

        q, k, v, g, gk, gv, beta, A_log, dt_bias, initial_state, cu_seqlens = (
            _c(x) for x in (q, k, v, g, gk, gv, beta, A_log, dt_bias, initial_state, cu_seqlens)
        )
    return orig_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        inplace_final_state=inplace_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        out=out,
    )


def _run_ascendc_fwd(
    *,
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    scale: float,
    initial_state,
    output_final_state: bool,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    state_v_first: bool,
    cu_seqlens,
    parsed_cu: Optional[Tuple[int, list[int], int]],
    out,
):
    import torch

    B, T, H, K = (int(x) for x in q.shape)
    HV = int(v.shape[2])
    V = int(v.shape[3])
    use_gate_in_kernel = A_log is not None

    if parsed_cu is None:
        num_seqs = B
        total_active_tokens = B * T
        prefix = 0
        lengths: list[int] = [T] * B
        t_end = total_active_tokens
    else:
        prefix, lengths, t_end = parsed_cu
        num_seqs = len(lengths)
        total_active_tokens = sum(lengths)

    # Empty sequence / all-empty varlen: no tokens to process; preserve state and out contract.
    if total_active_tokens == 0:
        attn_out = out if out is not None else torch.empty_like(v)
        if inplace_final_state:
            final_state = initial_state
        elif output_final_state:
            if initial_state is None:
                final_state = torch.zeros((num_seqs, HV, V, K), dtype=torch.float32, device=q.device)
            else:
                final_state = initial_state.to(torch.float32).clone().contiguous()
        else:
            final_state = None
        _record_route(
            route="ascendc",
            reason="empty_sequence",
            q=q,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            output_final_state=output_final_state,
            inplace_final_state=inplace_final_state,
            empty_short_circuit=True,
        )
        return attn_out, final_state

    # Prepare V-first work_state [num_seqs, HV, V=128, K=128] for npu_recurrent_gated_delta_rule.
    # Native AscendC recurrence uses [V, K] (K contiguous, stride[-1] == 1).
    direct_inplace_state = False
    if inplace_final_state:
        if state_v_first:
            work_state = initial_state
            direct_inplace_state = True
        else:
            work_state = initial_state.transpose(-1, -2).contiguous()
    else:
        if initial_state is None:
            work_state = torch.zeros((num_seqs, HV, V, K), dtype=torch.float32, device=q.device)
        elif state_v_first:
            work_state = initial_state.to(torch.float32).clone().contiguous()
        else:
            work_state = initial_state.transpose(-1, -2).to(torch.float32).contiguous()

    # Flatten inputs to [T_flat, H/HV, 128] and construct INT32 metadata on q.device.
    if parsed_cu is None:
        q_3d = q.contiguous().view(total_active_tokens, H, K)
        k_3d = k.contiguous().view(total_active_tokens, H, K)
        v_3d = v.contiguous().view(total_active_tokens, HV, V)
        beta_2d = beta.contiguous().view(total_active_tokens, HV)
        g_2d = g.contiguous().view(total_active_tokens, HV) if g is not None else None
        actual_seq_lengths = torch.tensor([0] + lengths, dtype=torch.int32, device=q.device)
        ssm_state_indices = torch.arange(B, dtype=torch.int32, device=q.device).repeat_interleave(T)
    else:
        q_3d = q[0, :t_end].contiguous()
        k_3d = k[0, :t_end].contiguous()
        v_3d = v[0, :t_end].contiguous()
        beta_2d = beta[0, :t_end].contiguous()
        g_2d = g[0, :t_end].contiguous() if g is not None else None
        actual_seq_lengths = torch.tensor([prefix, *lengths], dtype=torch.int32, device=q.device)
        lengths_t = torch.tensor(lengths, dtype=torch.int64, device=q.device)
        valid_indices = torch.repeat_interleave(
            torch.arange(num_seqs, dtype=torch.int32, device=q.device),
            lengths_t,
        )
        if prefix > 0:
            ssm_state_indices = torch.cat(
                [torch.zeros(prefix, dtype=torch.int32, device=q.device), valid_indices],
                dim=0,
            )
        else:
            ssm_state_indices = valid_indices

    a_log_in = A_log.contiguous() if use_gate_in_kernel else None
    dt_bias_in = dt_bias.contiguous() if (use_gate_in_kernel and dt_bias is not None) else None

    _record_route(
        route="ascendc",
        reason="supported",
        q=q,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
        inplace_final_state=inplace_final_state,
    )

    npu_op = _load_npu_recurrent_gated_delta_rule()
    out_3d = npu_op(
        q_3d,
        k_3d,
        v_3d,
        work_state,
        beta=beta_2d,
        scale=float(scale),
        actual_seq_lengths=actual_seq_lengths,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=None,
        g=g_2d,
        gk=None,
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel=bool(use_gate_in_kernel),
        A_log=a_log_in,
        dt_bias=dt_bias_in,
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval and use_beta_sigmoid_in_kernel),
    )

    # Restore output layout and preserve caller-provided out buffer identity.
    if parsed_cu is None:
        out_4d = out_3d.view(B, T, HV, V)
        if out is not None:
            out.copy_(out_4d)
            attn_out = out
        else:
            attn_out = out_4d
    else:
        if out is not None:
            if prefix == 0 and t_end == T:
                out[0].copy_(out_3d)
            else:
                out[0, prefix:t_end].copy_(out_3d[prefix:t_end])
            attn_out = out
        elif prefix == 0 and t_end == T:
            attn_out = out_3d.view(1, T, HV, V)
        else:
            attn_out = torch.empty_like(v)
            attn_out[0, prefix:t_end].copy_(out_3d[prefix:t_end])

    # Restore final_state layout and inplace contract.
    if inplace_final_state:
        if not direct_inplace_state:
            initial_state.copy_(work_state.transpose(-1, -2))
        final_state = initial_state
    elif output_final_state:
        final_state = work_state if state_v_first else work_state.transpose(-1, -2).contiguous()
    else:
        final_state = None

    return attn_out, final_state


def _fused_recurrent_gdn_fwd_impl(
    q,
    k,
    v,
    g=None,
    gk=None,
    gv=None,
    beta=None,
    A_log=None,
    dt_bias=None,
    scale: Optional[float] = None,
    initial_state=None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens=None,
    out=None,
    *,
    _guard_contiguous: bool = False,
):
    import torch

    if scale is None:
        scale = float(k.shape[-1]) ** -0.5
    if beta is None:
        beta = torch.ones_like(v[..., 0])

    supported, reason, parsed_cu = _can_use_ascendc(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=inplace_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        out=out,
    )
    if supported:
        return _run_ascendc_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=float(scale),
            initial_state=initial_state,
            output_final_state=bool(output_final_state),
            inplace_final_state=bool(inplace_final_state),
            use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
            use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            state_v_first=bool(state_v_first),
            cu_seqlens=cu_seqlens,
            parsed_cu=parsed_cu,
            out=out,
        )

    _record_route(
        route="fallback",
        reason=reason,
        q=q,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        output_final_state=output_final_state,
        inplace_final_state=inplace_final_state,
    )
    return _call_original_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        inplace_final_state=inplace_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        out=out,
        guard_contiguous=_guard_contiguous,
    )


def fused_recurrent_gated_delta_rule_fwd(
    q,
    k,
    v,
    g=None,
    gk=None,
    gv=None,
    beta=None,
    A_log=None,
    dt_bias=None,
    scale: Optional[float] = None,
    initial_state=None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens=None,
    out=None,
):
    """Drop-in adapter for ``fla.ops.gated_delta_rule.fused_recurrent.fused_recurrent_gated_delta_rule_fwd``."""
    return _fused_recurrent_gdn_fwd_impl(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        inplace_final_state=inplace_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        out=out,
        _guard_contiguous=False,
    )


def _get_autograd_function_cls():
    import torch

    class _FusedRecurrentGDNFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            q,
            k,
            v,
            g,
            gk,
            gv,
            beta,
            A_log,
            dt_bias,
            scale,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            state_v_first,
            cu_seqlens,
        ):
            return _fused_recurrent_gdn_fwd_impl(
                q=q,
                k=k,
                v=v,
                g=g,
                gk=gk,
                gv=gv,
                beta=beta,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                inplace_final_state=False,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                allow_neg_eigval=allow_neg_eigval,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                out=None,
                _guard_contiguous=True,
            )

        @staticmethod
        def backward(ctx, do, dht):
            raise NotImplementedError(
                "Backward pass is not implemented yet and we do not have plans to implement it "
                "because we haven't figured out how to compute dg without materializing the full "
                "hidden states for all time steps.",
            )

    return _FusedRecurrentGDNFunction


_AUTOGRAD_FN_CLS = None


def fused_recurrent_gated_delta_rule(
    q,
    k,
    v,
    g=None,
    gk=None,
    gv=None,
    beta=None,
    scale: Optional[float] = None,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    A_log=None,
    dt_bias=None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens=None,
    **kwargs,
):
    """Drop-in adapter for ``fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule``."""
    global _AUTOGRAD_FN_CLS
    import torch

    if "transpose_state_layout" in kwargs:
        if state_v_first:
            raise ValueError(
                "Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`."
            )
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop("transpose_state_layout")
    if kwargs:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(kwargs))}")

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                "Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                "The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    H, HV = k.shape[2], v.shape[2]
    if HV % H != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by "
            f"num_heads (H={H}), but got HV % H = {HV % H}"
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if beta is None:
        beta = torch.ones_like(v[..., 0])
    if use_gate_in_kernel:
        if A_log is None:
            raise ValueError("`A_log` must be provided when `use_gate_in_kernel=True`.")
        if g is None:
            raise ValueError("`g` (raw pre-activation) must be provided when `use_gate_in_kernel=True`.")
    else:
        A_log = None
        dt_bias = None
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")

    needs_autograd = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (q, k, v, g, gk, gv, beta, A_log, dt_bias, initial_state)
    )
    if needs_autograd:
        if _AUTOGRAD_FN_CLS is None:
            _AUTOGRAD_FN_CLS = _get_autograd_function_cls()
        return _AUTOGRAD_FN_CLS.apply(
            q,
            k,
            v,
            g,
            gk,
            gv,
            beta,
            A_log,
            dt_bias,
            scale,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            state_v_first,
            cu_seqlens,
        )

    return _fused_recurrent_gdn_fwd_impl(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        inplace_final_state=False,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        out=None,
        _guard_contiguous=True,
    )


def install_fla_recurrent_gdn_adapter() -> bool:
    """Patch ``fla.ops.gated_delta_rule`` recurrent entrypoints to route supported calls to Ascend C."""
    if _ORIGINALS:
        return False

    _load_npu_recurrent_gated_delta_rule()
    required_targets = (
        ("fla.ops.gated_delta_rule.fused_recurrent", "fused_recurrent_gated_delta_rule_fwd", fused_recurrent_gated_delta_rule_fwd),
        ("fla.ops.gated_delta_rule.fused_recurrent", "fused_recurrent_gated_delta_rule", fused_recurrent_gated_delta_rule),
        ("fla.ops.gated_delta_rule", "fused_recurrent_gated_delta_rule", fused_recurrent_gated_delta_rule),
    )
    optional_targets = (
        ("fla.ops.gated_delta_rule.fused_recurrent", "fused_recurrent_gdn", fused_recurrent_gated_delta_rule),
        ("fla.ops.gated_delta_rule", "fused_recurrent_gdn", fused_recurrent_gated_delta_rule),
    )
    loaded = []
    for mod_name, attr_name, replacement in required_targets:
        module = importlib.import_module(mod_name)
        loaded.append((module, mod_name, attr_name, getattr(module, attr_name), replacement))
    for mod_name, attr_name, replacement in optional_targets:
        module = importlib.import_module(mod_name)
        if hasattr(module, attr_name):
            loaded.append((module, mod_name, attr_name, getattr(module, attr_name), replacement))

    for module, mod_name, attr_name, original, replacement in loaded:
        _ORIGINALS[(mod_name, attr_name)] = original
        setattr(module, attr_name, replacement)
    return True


def remove_fla_recurrent_gdn_adapter() -> bool:
    """Restore the original ``fla.ops.gated_delta_rule`` recurrent entrypoints."""
    if not _ORIGINALS:
        return False
    for (mod_name, attr_name), original in tuple(_ORIGINALS.items()):
        module = importlib.import_module(mod_name)
        setattr(module, attr_name, original)
    _ORIGINALS.clear()
    return True


def is_fla_recurrent_gdn_adapter_installed() -> bool:
    return bool(_ORIGINALS)


__all__ = [
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_gated_delta_rule_fwd",
    "get_last_route_event",
    "install_fla_recurrent_gdn_adapter",
    "is_fla_recurrent_gdn_adapter_installed",
    "remove_fla_recurrent_gdn_adapter",
    "set_route_observer",
]
