# SPDX-License-Identifier: BSD-3-Clause
"""Model-facing forward for continuous KDA context parallelism."""

import math
import struct
import sys
from typing import TYPE_CHECKING, NamedTuple

from .context import FlashKdaCpContext
from .session import _agree
from . import _native

_LAYOUT_IDS = {"BNSD": 0, "BSND": 1, "TND": 2, "NTD": 3}
_DEFAULT_SCALE = 128 ** -0.5
_PUBLIC_FORMATS = (0, 2, 30, 47)

if TYPE_CHECKING:
    from torch import Tensor


class FlashKdaCpFwdResult(NamedTuple):
    """Local attention output, optional end state and the paired backward caches."""

    out: "Tensor"
    final_state: "Tensor | None"
    H0: "Tensor | None"
    aqk: "Tensor | None"
    akk: "Tensor | None"
    gk: "Tensor | None"
    w: "Tensor | None"
    qg: "Tensor | None"
    kg: "Tensor | None"
    v_new: "Tensor | None"
    h: "Tensor | None"
    q_hat: "Tensor | None"
    k_hat: "Tensor | None"
    q_rstd: "Tensor | None"
    k_rstd: "Tensor | None"
    beta_eff: "Tensor | None"


def _normalize_gate(enabled, safe, bound, alpha, bias):
    if not enabled:
        return None, None, 0.0
    if bound is None:
        if safe:
            raise ValueError("lower_bound is required when safe_gate and use_gate_in_kernel are True")
        if alpha is None:
            raise ValueError("A_log is required for the raw Softplus gate")
        return alpha, bias, 0.0
    # Half the smallest positive FP32 subnormal rounds to zero (ties to even).
    if type(bound) not in (float, int) or not -5 <= bound < -(2.0 ** -150):
        raise ValueError("lower_bound must be in [-5, 0) and remain negative in FP32")
    return alpha, bias, float(bound)


def _validate_views(tensors):
    # Match GatherStrides in host tiling. Size-one axes may have zero stride.
    for tensor in tensors:
        if tensor.is_contiguous():
            continue
        span = 1
        for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
            if stride < 0 or (size > 1 and stride < span):
                raise ValueError("Q/K/V/g/beta require positive strides and non-overlapping axes")
            span += (size - 1) * stride


def _validate_fast_inputs(layout_id, device, max_heads, tokens, q, k, v, g, beta, A_log, dt_bias, scale):
    import torch
    tensor_cls = torch.Tensor
    if not (isinstance(q, tensor_cls) and isinstance(k, tensor_cls) and
            isinstance(v, tensor_cls) and isinstance(g, tensor_cls) and
            isinstance(beta, tensor_cls)):
        raise TypeError("q, k, v, g and beta must be tensors")
    if (A_log is not None and not isinstance(A_log, tensor_cls)) or (
            dt_bias is not None and not isinstance(dt_bias, tensor_cls)):
        raise TypeError("A_log and dt_bias must be tensors or None")

    q_shape = q.shape
    v_shape = v.shape
    head_limit = 128 if max_heads > 128 else max_heads
    if layout_id < 2:  # BNSD (0) or BSND (1)
        if (len(q_shape) != 4 or len(v_shape) != 4 or q_shape[0] != 1 or v_shape[0] != 1 or
                q_shape[3] != 128 or v_shape[3] != 128):
            raise ValueError("BNSD/BSND requires rank-4 Q/K/V/g with B=1 and K=V=128")
        qk_heads = q_shape[1] if layout_id == 0 else q_shape[2]
        q_tok = q_shape[2] if layout_id == 0 else q_shape[1]
        heads = v_shape[1] if layout_id == 0 else v_shape[2]
        tok = v_shape[2] if layout_id == 0 else v_shape[1]
        if tok != tokens or q_tok != tokens or not (1 <= heads <= head_limit):
            raise ValueError("v/q shape must match the CP batch and session head capacity (1..min(128, num_heads))")
        if not (1 <= qk_heads <= heads) or heads % qk_heads != 0:
            raise ValueError("GVA requires 1 <= H <= HV <= session.num_heads and HV % H == 0")
        if k.shape != q_shape or g.shape != v_shape or beta.shape != v_shape[:3]:
            raise ValueError("q/k shapes must match and v/g/beta shapes must match")
    else:  # TND (2) or NTD (3)
        if len(q_shape) != 3 or len(v_shape) != 3 or q_shape[2] != 128 or v_shape[2] != 128:
            raise ValueError("TND/NTD requires rank-3 Q/K/V/g with K=V=128")
        qk_heads = q_shape[1] if layout_id == 2 else q_shape[0]
        q_tok = q_shape[0] if layout_id == 2 else q_shape[1]
        heads = v_shape[1] if layout_id == 2 else v_shape[0]
        tok = v_shape[0] if layout_id == 2 else v_shape[1]
        if tok != tokens or q_tok != tokens or not (1 <= heads <= head_limit):
            raise ValueError("v/q shape must match the CP batch and session head capacity (1..min(128, num_heads))")
        if not (1 <= qk_heads <= heads) or heads % qk_heads != 0:
            raise ValueError("GVA requires 1 <= H <= HV <= session.num_heads and HV % H == 0")
        if k.shape != q_shape or g.shape != v_shape or beta.shape != v_shape[:2]:
            raise ValueError("q/k shapes must match and v/g/beta shapes must match")

    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and
            g.is_contiguous() and beta.is_contiguous()):
        _validate_views((q, k, v, g, beta))

    bf16 = torch.bfloat16
    fp32 = torch.float32
    gate_dtype, beta_dtype = g.dtype, beta.dtype
    if (q.dtype != bf16 or k.dtype != bf16 or v.dtype != bf16 or
            gate_dtype not in (bf16, fp32) or beta_dtype not in (bf16, fp32)):
        raise ValueError("unsupported q/k/v/g/beta dtype")
    if (q.device != device or k.device != device or v.device != device or
            g.device != device or beta.device != device):
        raise ValueError("all inputs must be on the session NPU device")
    if A_log is not None:
        if (A_log.dtype != fp32 or A_log.ndim != 1 or A_log.shape[0] != heads or
                A_log.device != device or not A_log.is_contiguous()):
            raise ValueError("A_log must be contiguous FP32 [HV] on the session NPU")
    if dt_bias is not None:
        bias_shape = dt_bias.shape
        if (dt_bias.dtype != fp32 or not (
                (len(bias_shape) == 2 and bias_shape[0] == heads and bias_shape[1] == 128) or
                (len(bias_shape) == 1 and bias_shape[0] == heads * 128)) or
                dt_bias.device != device or not dt_bias.is_contiguous()):
            raise ValueError("dt_bias must be contiguous FP32 [H,128] or [H*128] on the session NPU")
    # Resolve the accessor once per call. A tensor's storage can change in
    # place, so never cache format results by object identity or data pointer.
    try:
        get_format = sys.modules["torch_npu"].get_npu_format
        public = _PUBLIC_FORMATS
        valid = (get_format(q) in public and get_format(k) in public and get_format(v) in public and
                 get_format(g) in public and get_format(beta) in public and
                 (A_log is None or get_format(A_log) in public) and
                 (dt_bias is None or get_format(dt_bias) in public))
    except Exception as exc:
        raise ValueError(f"cannot inspect physical NPU formats: {exc}") from exc
    if not valid:
        raise ValueError("all inputs must use public NPU formats")
    if scale is None:
        scale_val = _DEFAULT_SCALE
    elif type(scale) is float:
        scale_val = scale
    elif isinstance(scale, bool) or not isinstance(scale, (float, int)):
        raise ValueError("scale must be a finite number")
    else:
        scale_val = float(scale)
    if not (-3.4028234663852886e38 <= scale_val <= 3.4028234663852886e38):
        if not math.isfinite(scale_val):
            raise ValueError("scale must be finite")
        struct.pack("=f", scale_val)
    return heads, scale_val


def _prepare_initial_state(state, mask, meta, hv, device):
    import torch
    total = len(meta.global_cu_seqlens) - 1
    # Each logical shard has at most one leading continuation. The back
    # shard can repeat a request id or skip intervening global requests.
    parts = ((0, meta.front_count), (meta.front_count, meta.num_segments)) if meta.front_count else (
        (0, meta.num_segments),)
    first = meta.part_pre or (meta.pre_num_ranks,)
    spans = [(i + int(p > 0), j) for (i, j), p in zip(parts, first)]
    starts = sum(j-i for i, j in spans)
    if (not isinstance(state, torch.Tensor) or state.ndim != 4 or
            state.shape[0] not in (total, starts) or state.shape[1:] != (hv, 128, 128) or
            state.device != device or state.dtype != torch.float32 or not state.is_contiguous() or
            sys.modules["torch_npu"].get_npu_format(state) not in _PUBLIC_FORMATS):
        raise ValueError("initial_state must be contiguous FP32 [global requests or local starts,HV,128,128]")
    if state.requires_grad and torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
        raise NotImplementedError("initial_state backward is unavailable")
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.device != device or
            mask.dtype != torch.bool or mask.ndim != 1 or mask.numel() not in (total, starts) or
                                 sys.modules["torch_npu"].get_npu_format(mask) not in _PUBLIC_FORMATS):
        raise ValueError("has_initial_state must be a device bool vector for global requests or local starts")
    stream = torch.npu.current_stream()
    state.record_stream(stream)
    if mask is None:
        if not meta.front_count and state.shape[0] == total:
            return state, meta.global_seq_start
        if state.shape[0] == starts == meta.num_segments:
            return state, 0
    else:
        mask.record_stream(stream)
    aligned = state.new_zeros((meta.num_segments, hv, 128, 128))
    local = 0
    for i, j in spans:
        if j <= i:
            continue
        seq = meta.local_seg_seq_ids[i]
        row = seq if state.shape[0] == total else local
        src = state[row:row+j-i]
        if mask is None:
            aligned[i:j].copy_(src)
        else:
            row = seq if mask.numel() == total else local
            valid = mask[row:row+j-i, None, None, None]
            torch.where(valid, src, aligned[i:j], out=aligned[i:j])
        local += j-i
    return aligned, 0


def _save_policy(inputs, full, intermediate):
    import torch
    if type(full) is not bool or type(intermediate) is not bool:
        raise ValueError("cache flags must be bool")
    training = (torch.is_grad_enabled() and not torch.is_inference_mode_enabled() and
                any(x is not None and x.requires_grad for x in inputs))
    if full and not training:
        raise ValueError("disable_recompute requires training")
    return training, full, full or intermediate


def _cache_specs(t, heads, hv, segments, chunks, training, full, intermediate, norm, sigmoid):
    """(shape, element bytes) in the fourteen optional ACLNN output slots."""
    result = [None] * 14
    if training:
        result[0] = ((segments, hv, 128, 128), 4)
        result[1:3] = [((1, hv, t, 64), 2)] * 2
        if norm:
            result[9:11] = [((1, heads, t, 128), 2)] * 2
            result[11:13] = [((1, heads, t), 4)] * 2
        if sigmoid:
            result[13] = ((1, hv, t), 4)
        if full:
            result[3] = ((1, hv, t, 128), 4)
            result[4:8] = [((1, hv, t, 128), 2)] * 4
    if intermediate or full:
        result[8] = ((chunks, hv, 128, 128), 2)
    return result


def flash_kda_cp(q, k, v, g, beta, *, cp_context, A_log=None, dt_bias=None,
                 initial_state=None, has_initial_state=None, scale=None, layout="BSND",
                 use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                 use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, lower_bound=None,
                 output_final_state=False, return_intermediate_states=False,
                 disable_recompute=False, state_v_first=False, safe_gate=False) -> FlashKdaCpFwdResult:
    """Run the A3 forward. Only Q and K use H. Outputs always use HV."""
    if not isinstance(cp_context, FlashKdaCpContext):
        raise TypeError("expected FlashKdaCpContext")
    session = cp_context.session
    session._check()
    error = signature = None
    try:
        if allow_neg_eigval:
            raise NotImplementedError("unsupported A3 inference option")
        if layout not in _LAYOUT_IDS:
            raise ValueError("expected BSND, BNSD, TND or NTD")
        alpha, bias, bound = _normalize_gate(use_gate_in_kernel, safe_gate, lower_bound, A_log, dt_bias)
        inputs = (q, k, v, g, beta)
        hv, factor = _validate_fast_inputs(_LAYOUT_IDS[layout], session.device, session.num_heads,
                                           cp_context.metadata.num_tokens, *inputs, alpha, bias, scale)
        training, full, save_h = _save_policy((*inputs, alpha, bias), disable_recompute, return_intermediate_states)
        if session._protocol >= 2 and (training or save_h):
            raise ValueError("A3 checkpoints require auto or relay")
        if training:
            inputs = tuple(x.detach() for x in inputs)
            alpha = None if alpha is None else alpha.detach()
            bias = None if bias is None else bias.detach()
        if bias is not None:
            bias = bias.view(hv, 128)
        if type(output_final_state) is not bool or type(state_v_first) is not bool:
            raise ValueError("state flags must be bool")
        seed, offset = None, 0
        if initial_state is not None or has_initial_state is not None:
            seed, offset = _prepare_initial_state(initial_state, has_initial_state, cp_context.metadata,
                                                  hv, session.device)
        signature = (cp_context.batch_id, cp_context.partition_layout, layout, q.shape, hv, factor, bound, safe_gate,
                     use_gate_in_kernel, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, alpha is not None,
                     g.dtype, beta.dtype, bias is not None, seed is not None,
                     output_final_state, state_v_first, training, full, save_h, session._protocol,
                     layout in ("BSND", "TND") or training or save_h or
                     any(not x.is_contiguous() for x in inputs))
    except (ValueError, TypeError, NotImplementedError, OverflowError, RuntimeError) as exc:
        error = exc
    if session.strict_agree:
        _agree(session.group, signature, error)
    if error:
        raise error
    final = (v.new_empty((cp_context.metadata.num_segments, hv, 128, 128),
                         dtype=sys.modules["torch"].float32) if output_final_state else None)

    caches = (None,) * 14
    if save_h or training:
        torch = sys.modules["torch"]
        meta = cp_context.metadata
        heads = q.shape[-2 if layout in ("TND", "BSND") else -3]
        # A folded rank can have two unrelated incoming continuations.
        rows = meta.num_segments if seed is not None or cp_context.partition_layout else 1
        specs = _cache_specs(meta.num_tokens, heads, hv, rows, meta.num_chunks,
                             training, full, save_h, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel)
        caches = tuple(None if spec is None else v.new_empty(
            spec[0], dtype=torch.bfloat16 if spec[1] == 2 else torch.float32) for spec in specs)
    out = _native.forward(cp_context, inputs, alpha, layout, factor, bound, safe_gate, use_gate_in_kernel,
                          use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, hv, bias, seed, offset,
                          final, state_v_first, caches, full)
    return FlashKdaCpFwdResult(out, final, *caches)
