"""Production AscendC KDA adapter for upstream ``fla.ops.kda``.

Replaces ``fla.ops.kda.chunk.ChunkKDAFunction`` and wires AscendC KDA/CP
operators into the real upstream execution path while preserving:

- Upstream ``chunk_kda`` parameter validation, deprecation warnings, and
  NPU graph-mode / CP exception semantics.
- Multi-card Context Parallelism (contiguous and zigzag layouts) using
  ``npu_pre_process_fwd_kernel_merged``, ``npu_pre_process_bwd_kernel_merged``,
  HCCL ``all_gather_into_tensor``, and ``npu_merge_fwd_bwd_kernel``.
- Single-card Intra-Card CP routing via upstream ``IntraCardCPBackend`` and
  ``fla.ops.common.intracard_cp`` (preserving cache reuse and ``FLA_INTRACARD_CP``).
- Optional per-process call counters (``FLA_NPU_TRACE_CALLS=1``) to prove
  which backend executed in single-card and multi-card worker processes.
"""

from __future__ import annotations

import collections
import importlib
import json
import os
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from fla_npu.ops import ascendc as ac

from .recurrent_kda import (
    install_fla_recurrent_kda_adapter,
    remove_fla_recurrent_kda_adapter,
)

_ORIGINAL_CHUNK_FUNCTION: Optional[type] = None
_INSTALLED_RECURRENT_ADAPTER: bool = False
_CALL_COUNTS: "collections.Counter[str]" = collections.Counter()


def _trace(tag: str) -> None:
    _CALL_COUNTS[tag] += 1
    if os.environ.get("FLA_NPU_TRACE_CALLS") == "1":
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else -1
        print(
            json.dumps({"fla_npu_kda_trace": tag, "rank": rank, "count": _CALL_COUNTS[tag]}),
            flush=True,
        )


def get_fla_kda_call_counts() -> Dict[str, int]:
    """Return a snapshot of AscendC KDA/CP adapter invocation counts."""
    return dict(_CALL_COUNTS)


def reset_fla_kda_call_counts() -> None:
    """Reset the adapter invocation counters."""
    _CALL_COUNTS.clear()


def _cu_to_host_list(
    cu_seqlens: Optional[torch.Tensor],
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
) -> Optional[list[int]]:
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    if src is None:
        return None
    if isinstance(src, torch.Tensor):
        return [int(x) for x in src.detach().cpu().tolist()]
    return [int(x) for x in src]


def _canonical_chunk_indices(cu_host: Sequence[int], chunk_size: int) -> list[int]:
    indices: list[int] = []
    for seq_idx in range(len(cu_host) - 1):
        length = cu_host[seq_idx + 1] - cu_host[seq_idx]
        num_chunks = (length + chunk_size - 1) // chunk_size
        for c in range(num_chunks):
            indices.append(seq_idx)
            indices.append(c)
    return indices


def _to_bnsd(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    if tensor.ndim == 4:
        return tensor.permute(0, 2, 1, 3).contiguous()
    if tensor.ndim == 3:
        return tensor.permute(0, 2, 1).contiguous()
    return tensor.contiguous()


def _to_bsnd(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    if tensor.ndim == 4:
        return tensor.permute(0, 2, 1, 3).contiguous()
    if tensor.ndim == 3:
        return tensor.permute(0, 2, 1).contiguous()
    return tensor.contiguous()


def _cp_fwd_pre_process(
    kg: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    cu_host: Sequence[int],
    chunk_size: int,
    state_v_first: bool,
    cp_context: Any,
) -> torch.Tensor:
    """Compute cross-rank initial states using AscendC pre_process + HCCL + merge."""
    from fla.ops.cp.comm import all_gather_into_tensor

    rank = dist.get_rank(group=cp_context.group)
    world_size = dist.get_world_size(group=cp_context.group)
    n_seqs = len(cu_host) - 1
    hv, k_dim = kg.shape[1], kg.shape[3]
    v_dim = u.shape[3]
    state_shape = (n_seqs, hv, v_dim, k_dim) if state_v_first else (n_seqs, hv, k_dim, v_dim)
    initial_state = torch.zeros(state_shape, dtype=torch.float32, device=kg.device)

    if cp_context.layout == "zigzag":
        fns = cp_context.front_num_seqs
        hm = torch.zeros((2, hv, k_dim, v_dim + k_dim), dtype=torch.float32, device=kg.device)
        windows = (list(cu_host[fns - 1 : fns + 1]), list(cu_host[-2:]))
        for part, (cu_win, is_last) in enumerate(zip(windows, cp_context.is_last_by_part)):
            if not is_last and cu_win[1] > cu_win[0]:
                _trace("cp_pre_process_fwd")
                hm[part] = ac.npu_pre_process_fwd_kernel_merged(
                    kg, w, u, gk=gk, cu_seqlens=cu_win, chunk_size=chunk_size
                )[0]
        ag_hm, _ = all_gather_into_tensor(hm, group=cp_context.group)
        slots = torch.cat([ag_hm[:, 0], ag_hm[:, 1].flip(0)], dim=0).contiguous()
        for part in range(2):
            if not cp_context.is_first_by_part[part]:
                _trace("cp_merge_fwd")
                merge_rank = rank if part == 0 else 2 * world_size - 1 - rank
                target = initial_state[0] if part == 0 else initial_state[fns]
                ac.npu_merge_fwd_bwd_kernel(
                    target,
                    slots,
                    cp_context.pre_num_ranks_by_part[part],
                    merge_rank,
                    forward=True,
                    state_v_first=state_v_first,
                )
        return initial_state

    hm = torch.zeros((hv, k_dim, v_dim + k_dim), dtype=torch.float32, device=kg.device)
    cu_last = list(cu_host[-2:])
    if not cp_context.is_last_rank and cu_last[1] > cu_last[0]:
        _trace("cp_pre_process_fwd")
        hm = ac.npu_pre_process_fwd_kernel_merged(
            kg, w, u, gk=gk, cu_seqlens=cu_last, chunk_size=chunk_size
        )[0]
    ag_hm, _ = all_gather_into_tensor(hm, group=cp_context.group)
    if not cp_context.is_first_rank:
        _trace("cp_merge_fwd")
        ac.npu_merge_fwd_bwd_kernel(
            initial_state[0],
            ag_hm,
            cp_context.pre_num_ranks,
            rank,
            forward=True,
            state_v_first=state_v_first,
        )
    return initial_state


def _cp_bwd_pre_process(
    qg: torch.Tensor,
    kg: torch.Tensor,
    w: torch.Tensor,
    do_bnsd: torch.Tensor,
    dv_local: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
    cu_host: Sequence[int],
    chunk_size: int,
    state_v_first: bool,
    cp_context: Any,
) -> torch.Tensor:
    """Compute cross-rank terminal state gradients using AscendC pre_process_bwd + HCCL + merge."""
    from fla.ops.cp.comm import all_gather_into_tensor

    rank = dist.get_rank(group=cp_context.group)
    world_size = dist.get_world_size(group=cp_context.group)
    n_seqs = len(cu_host) - 1
    hv, k_dim = qg.shape[1], qg.shape[3]
    v_dim = do_bnsd.shape[3]
    state_shape = (n_seqs, hv, v_dim, k_dim) if state_v_first else (n_seqs, hv, k_dim, v_dim)
    dht = torch.zeros(state_shape, dtype=torch.float32, device=qg.device)

    if cp_context.layout == "zigzag":
        fns = cp_context.front_num_seqs
        dhm = torch.zeros((2, hv, k_dim, v_dim + k_dim), dtype=torch.float32, device=qg.device)
        windows = (list(cu_host[:2]), list(cu_host[fns : fns + 2]))
        for part, (cu_win, is_first) in enumerate(zip(windows, cp_context.is_first_by_part)):
            if not is_first and cu_win[1] > cu_win[0]:
                _trace("cp_pre_process_bwd")
                dhm[part] = ac.npu_pre_process_bwd_kernel_merged(
                    qg,
                    kg,
                    w,
                    do_bnsd,
                    dv_local,
                    scale,
                    chunk_size,
                    gk=gk,
                    cu_seqlens=cu_win,
                )
        ag_dhm, _ = all_gather_into_tensor(dhm, group=cp_context.group)
        slots = torch.cat([ag_dhm[:, 0], ag_dhm[:, 1].flip(0)], dim=0).contiguous()
        for part in range(2):
            if not cp_context.is_last_by_part[part]:
                _trace("cp_merge_bwd")
                merge_rank = rank if part == 0 else 2 * world_size - 1 - rank
                target = dht[fns - 1] if part == 0 else dht[-1]
                ac.npu_merge_fwd_bwd_kernel(
                    target,
                    slots,
                    cp_context.post_num_ranks_by_part[part],
                    merge_rank,
                    forward=False,
                    state_v_first=state_v_first,
                )
        return dht

    dhm = torch.zeros((hv, k_dim, v_dim + k_dim), dtype=torch.float32, device=qg.device)
    cu_first = list(cu_host[:2])
    if not cp_context.is_first_rank and cu_first[1] > cu_first[0]:
        _trace("cp_pre_process_bwd")
        dhm = ac.npu_pre_process_bwd_kernel_merged(
            qg,
            kg,
            w,
            do_bnsd,
            dv_local,
            scale,
            chunk_size,
            gk=gk,
            cu_seqlens=cu_first,
        )
    ag_dhm, _ = all_gather_into_tensor(dhm, group=cp_context.group)
    if not cp_context.is_last_rank:
        _trace("cp_merge_bwd")
        ac.npu_merge_fwd_bwd_kernel(
            dht[-1],
            ag_dhm,
            cp_context.post_num_ranks,
            rank,
            forward=False,
            state_v_first=state_v_first,
        )
    return dht


def _intracard_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    scale: float,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    state_v_first: bool,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: Optional[torch.Tensor],
    safe_gate: bool,
    lower_bound: Optional[float],
    chunk_size: int,
    return_intermediate_states: bool,
):
    """Single-card intra-card CP forward preserving upstream IntraCardCPBackend."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.utils.index import prepare_chunk_indices

    _trace("intracard_kda_fwd")
    cu_host = _cu_to_host_list(cu_seqlens, cu_seqlens_cpu)
    k_dim, v_dim = int(q.shape[-1]), int(v.shape[-1])
    af = None if A_log is None else A_log.float().reshape(-1)
    bf = None if dt_bias is None else dt_bias.float().reshape(-1)

    # Use AscendC fwd_prepare (K=V=128) with zero-padding when K/V < 128;
    # slice back to logical (K, V) before dispatching to IntraCardCPBackend.
    pad_k = 128 - k_dim if k_dim < 128 else 0
    pad_v = 128 - v_dim if v_dim < 128 else 0
    if pad_k or pad_v:
        q_in = torch.nn.functional.pad(q, (0, pad_k)) if pad_k else q
        k_in = torch.nn.functional.pad(k, (0, pad_k)) if pad_k else k
        v_in = torch.nn.functional.pad(v, (0, pad_v)) if pad_v else v
        g_in = torch.nn.functional.pad(g, (0, pad_k)) if pad_k else g
        if bf is not None and pad_k:
            hv = int(v.shape[2])
            bf = torch.nn.functional.pad(bf.view(hv, k_dim), (0, pad_k)).reshape(-1)
    else:
        q_in, k_in, v_in, g_in = q, k, v, g

    prep = ac.npu_chunk_kda_fwd_prepare(
        q_in,
        k_in,
        v_in,
        g_in,
        beta,
        scale,
        chunk_size=chunk_size,
        layout="BSND",
        cu_seqlens=cu_host,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=af,
        dt_bias=bf,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        use_exp2=True,
        backward_mode="none",
    )
    gk, aqk, _, w, u, _, kg, qg_scaled = prep[:8]
    if pad_k:
        gk_u = gk[..., :k_dim]
        w_u = w[..., :k_dim]
        kg_u = kg[..., :k_dim]
    else:
        gk_u, w_u, kg_u = gk, w, kg
    u_u = u[..., :v_dim] if pad_v else u

    chunk_indices = prepare_chunk_indices(
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    # Dispatch through upstream chunk_gated_delta_rule_fwd_h so IntraCardCPBackend
    # and _intracard_cache operate with full upstream semantics.
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=_to_bsnd(kg_u),
        w=_to_bsnd(w_u),
        u=_to_bsnd(u_u),
        gk=_to_bsnd(gk_u),
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_indices=chunk_indices,
        chunk_offsets=None,
    )

    v_new_bnsd = _to_bnsd(v_new)
    if pad_v:
        v_new_bnsd = torch.nn.functional.pad(v_new_bnsd, (0, pad_v))
    if pad_k or pad_v:
        if state_v_first:
            h_pad = torch.nn.functional.pad(h, (0, pad_k, 0, pad_v))
        else:
            h_pad = torch.nn.functional.pad(h, (0, pad_v, 0, pad_k))
    else:
        h_pad = h

    o = ac.npu_chunk_kda_fwd_finalize(
        qg_scaled,
        aqk,
        v_new_bnsd,
        h_pad.to(q.dtype),
        output_layout="BSND",
        state_v_first=state_v_first,
        cu_seqlens=cu_host,
    )
    if pad_v:
        o = o[..., :v_dim].contiguous()
    if return_intermediate_states:
        return o.type_as(q), final_state, h.to(q.dtype)
    return o.type_as(q), final_state


class FlaNpuChunkKDAFunction(torch.autograd.Function):
    """Autograd bridge routing upstream chunk_kda to AscendC KDA & CP kernels."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: Optional[torch.Tensor],
        dt_bias: Optional[torch.Tensor],
        scale: float,
        initial_state: Optional[torch.Tensor],
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: Optional[torch.LongTensor] = None,
        cu_seqlens_cpu: Optional[torch.LongTensor] = None,
        safe_gate: bool = False,
        lower_bound: Optional[float] = None,
        chunk_size: int = 64,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        cp_context: Any = None,
        use_graph: bool = False,
        max_num_seqs: Optional[int] = None,
    ):
        # 1. NPU Graph Mode: zero host-syncs, fused single-kernel static index builder,
        #    and graph-resident saved tensors to eliminate redundant backward recompute.
        if use_graph:
            from fla.ops.common.gate import fused_beta_sigmoid
            from fla.ops.kda.chunk_fwd import chunk_kda_fwd
            from fla_npu.ops.triton.triton_core.graph_index import prepare_chunk_indices_static_fast

            _trace("graph_kda_fwd")
            # Promote BF16 Q/K/V to FP32 for K <= 64 in graph mode BEFORE L2Norm
            # to match AscendC eager's FP32 internal accumulation precision.
            promote_fp32 = q.dtype == torch.bfloat16 and q.shape[-1] <= 64
            q_in = q.float() if promote_fp32 else q
            k_in = k.float() if promote_fp32 else k
            v_in = v.float() if promote_fp32 else v

            q_rstd, k_rstd = None, None
            if use_qk_l2norm_in_kernel:
                try:
                    from fla_npu.ops.triton.triton_core.l2norm import l2norm_fwd as _l2norm_fwd
                except Exception:
                    from fla.modules.norm.l2norm import l2norm_fwd as _l2norm_fwd
                q_in, q_rstd = _l2norm_fwd(q_in)
                k_in, k_rstd = _l2norm_fwd(k_in)

            beta_raw = beta
            if use_beta_sigmoid_in_kernel:
                beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if allow_neg_eigval else 1.0)
            beta_in = beta.float() if promote_fp32 and beta.dtype == torch.bfloat16 else beta

            # Use chunk_size=32 internally for promoted FP32 graph training when
            # intermediate chunk states are not requested: outputs and gradients
            # are mathematically invariant to chunk_size, while 32-token FP32
            # tiles stay UB-resident (avoiding bwd_dhu / fwd_h UB spills).
            eff_chunk_size = (
                32
                if promote_fp32 and chunk_size == 64 and not return_intermediate_states
                else chunk_size
            )

            chunk_indices, chunk_offsets = None, None
            if cu_seqlens is not None:
                if max_num_seqs is None:
                    max_num_seqs = cu_seqlens.shape[0] - 1
                assert cu_seqlens.shape[0] - 1 == max_num_seqs, (
                    f"cu_seqlens must be padded with zero-length tail sequences to exactly "
                    f"max_num_seqs + 1 entries, got {cu_seqlens.shape[0] - 1} sequences "
                    f"with max_num_seqs={max_num_seqs}"
                )
                nt_max = (q.shape[1] + eff_chunk_size - 1) // eff_chunk_size + max_num_seqs - 1
                chunk_indices, chunk_offsets = prepare_chunk_indices_static_fast(
                    cu_seqlens=cu_seqlens,
                    chunk_size=eff_chunk_size,
                    nt_max=nt_max,
                )

            g_input = g
            g_in = g.float() if promote_fp32 and g.dtype == torch.bfloat16 else g
            # Keep forward intermediates resident in the NPU graph memory pool during
            # training to avoid launching 3 recompute kernels in backward replay.
            eff_disable_recompute = bool(
                disable_recompute
                or (
                    not return_intermediate_states
                    and any(ctx.needs_input_grad)
                )
            )
            (o, final_state, g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state_out) = chunk_kda_fwd(
                q=q_in,
                k=k_in,
                v=v_in,
                g=g_in,
                beta=beta_in,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                A_log=A_log,
                dt_bias=dt_bias,
                use_gate_in_kernel=use_gate_in_kernel,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                disable_recompute=eff_disable_recompute,
                return_intermediate_states=return_intermediate_states,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                chunk_size=eff_chunk_size,
                cp_context=cp_context,
                use_graph=True,
            )

            if return_intermediate_states:
                return o.type_as(q), final_state, h.type_as(q)

            ctx._mode = "graph"
            ctx.promote_fp32 = promote_fp32
            ctx.q_orig_dtype = q.dtype
            ctx.k_orig_dtype = k.dtype
            ctx.v_orig_dtype = v.dtype
            ctx.save_for_backward(
                q_in, q_rstd, k_in, k_rstd, v_in, g_cumsum, g_in, beta_raw, beta_in,
                A_log, dt_bias, Aqk, Akk, w, u, qg, kg, v_new, h,
                initial_state_out, cu_seqlens, chunk_indices, chunk_offsets,
            )
            ctx.g_orig_dtype = g.dtype
            ctx.use_graph = True
            ctx.chunk_size = eff_chunk_size
            ctx.safe_gate = safe_gate
            ctx.scale = scale
            ctx.lower_bound = lower_bound
            ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
            ctx.use_gate_in_kernel = use_gate_in_kernel
            ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
            ctx.allow_neg_eigval = allow_neg_eigval
            ctx.disable_recompute = eff_disable_recompute
            ctx.cp_context = cp_context
            ctx.state_v_first = state_v_first
            return o.type_as(q), final_state

        # 2. Single-card Intra-Card CP (inference_mode + varlen + FLA_INTRACARD_CP != 0).
        use_intracard_cp = (
            cp_context is None
            and cu_seqlens is not None
            and torch.is_inference_mode_enabled()
            and os.environ.get("FLA_INTRACARD_CP", "0") != "0"
        )
        if use_intracard_cp:
            return _intracard_kda_fwd(
                q, k, v, g, beta, A_log, dt_bias, scale,
                initial_state, output_final_state,
                use_qk_l2norm_in_kernel, use_gate_in_kernel,
                use_beta_sigmoid_in_kernel, allow_neg_eigval,
                state_v_first, cu_seqlens, cu_seqlens_cpu,
                safe_gate, lower_bound, chunk_size,
                return_intermediate_states,
            )

        # 3. Multi-Card Context Parallelism (K=V=128, C=64, BF16).
        if cp_context is not None and cp_context.group is not None:
            from fla.ops.cp.chunk_delta_h import compress_h0

            _trace("cp_kda_fwd")
            cu_host = _cu_to_host_list(cu_seqlens, cu_seqlens_cpu)
            af = None if A_log is None else A_log.float().reshape(-1)
            bf = None if dt_bias is None else dt_bias.float().reshape(-1)
            eff_safe_gate = bool(safe_gate and use_gate_in_kernel)
            prep = ac.npu_chunk_kda_fwd_prepare(
                q,
                k,
                v,
                g,
                beta,
                scale,
                chunk_size=chunk_size,
                layout="BSND",
                cu_seqlens=cu_host,
                safe_gate=eff_safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=af,
                dt_bias=bf,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                allow_neg_eigval=allow_neg_eigval,
                use_exp2=True,
                backward_mode="save" if disable_recompute else "recompute",
            )
            (
                gk, aqk, akk, w, u, qg, kg, qg_scaled,
                q_hat, k_hat, q_rstd, k_rstd, beta_eff,
            ) = prep

            # Run internal CP state tensors in native [K, V] layout (state_v_first=False)
            # and transpose returned states only if caller requested state_v_first=True.
            initial_state_full = _cp_fwd_pre_process(
                kg=kg,
                w=w,
                u=u,
                gk=gk,
                cu_host=cu_host,
                chunk_size=chunk_size,
                state_v_first=False,
                cp_context=cp_context,
            )
            h, v_new, final_state = ac.npu_chunk_fwd_h(
                kg,
                w,
                u,
                gk=gk,
                initial_state=initial_state_full,
                output_final_state=output_final_state,
                chunk_size=chunk_size,
                save_new_value=True,
                cu_seqlens=cu_host,
                use_exp2=True,
                state_v_first=False,
            )
            o = ac.npu_chunk_kda_fwd_finalize(
                qg_scaled,
                aqk,
                v_new,
                h,
                output_layout="BSND",
                state_v_first=False,
                cu_seqlens=cu_host,
            )
            if state_v_first and final_state is not None:
                final_state = final_state.transpose(-1, -2).contiguous()
            if return_intermediate_states:
                h_ret = h.transpose(-1, -2).contiguous() if state_v_first else h
                return o.type_as(q), final_state, h_ret.to(q.dtype)

            initial_state_saved = compress_h0(initial_state_full, context=cp_context)
            ctx._mode = "cp"
            ctx.cp_context = cp_context
            ctx.cu_host = cu_host
            ctx.opts = dict(
                scale=scale,
                chunk_size=chunk_size,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                allow_neg_eigval=allow_neg_eigval,
                disable_recompute=disable_recompute,
                state_v_first=state_v_first,
            )
            if disable_recompute:
                ctx.save_for_backward(
                    q, k, v, g, beta, A_log, dt_bias,
                    q_hat, k_hat, q_rstd, k_rstd, beta_eff,
                    gk, aqk, akk, w, qg, kg, v_new, h, initial_state_saved,
                )
            else:
                ctx.save_for_backward(
                    q, k, v, g, beta, A_log, dt_bias,
                    q_hat, k_hat, q_rstd, k_rstd, beta_eff,
                    None if use_gate_in_kernel else gk,
                    aqk, akk, None, None, None, None, None, initial_state_saved,
                )
            ctx.set_materialize_grads(False)
            return o.type_as(q), final_state

        # 4. Eager Non-CP AscendC KDA forward (Phase 1 proven path).
        _trace("eager_kda_fwd")
        B, T, H, K = q.shape
        HV, V = v.shape[-2:]
        gva_fp32_expand = q.dtype == torch.bfloat16 and K <= 64 and H != HV and HV % H == 0
        q_orig_dtype, k_orig_dtype, v_orig_dtype = q.dtype, k.dtype, v.dtype
        if gva_fp32_expand:
            g_rep = HV // H
            q_run = q.float().repeat_interleave(g_rep, dim=2)
            k_run = k.float().repeat_interleave(g_rep, dim=2)
            v_run = v.float()
            H_run = HV
        else:
            q_run, k_run, v_run = q, k, v
            H_run = H
        general_gate = A_log is None or not safe_gate
        cache_dtype = (
            torch.bfloat16
            if q_run.dtype == torch.bfloat16
            and (K, V, chunk_size) == (128, 128, 64)
            and not (use_gate_in_kernel and general_gate)
            else torch.float32
        )
        need_grad = any(ctx.needs_input_grad)
        qh = torch.empty((B, H_run, T, K), dtype=cache_dtype, device=q.device) if (use_qk_l2norm_in_kernel and need_grad) else None
        kh = torch.empty((B, H_run, T, K), dtype=cache_dtype, device=q.device) if (use_qk_l2norm_in_kernel and need_grad) else None
        qr = torch.empty((B, H_run, T), dtype=torch.float32, device=q.device) if (use_qk_l2norm_in_kernel and need_grad) else None
        kr = torch.empty((B, H_run, T), dtype=torch.float32, device=q.device) if (use_qk_l2norm_in_kernel and need_grad) else None
        be = torch.empty((B, HV, T), dtype=torch.float32, device=q.device) if (use_beta_sigmoid_in_kernel and need_grad) else None
        af = None if A_log is None else A_log.float().reshape(-1)
        bf = None if dt_bias is None else dt_bias.float().reshape(-1)

        opts = dict(
            scale=scale,
            chunk_size=chunk_size,
            layout="BSND",
            initial_state=initial_state,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=af,
            dt_bias=bf,
            disable_recompute=disable_recompute,
            state_v_first=state_v_first,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
        )
        out = ac.npu_chunk_kda_fwd(
            q_run, k_run, v_run, g, beta,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            return_intermediate_states=return_intermediate_states,
            q_hat_out=qh,
            k_hat_out=kh,
            q_rstd_out=qr,
            k_rstd_out=kr,
            beta_eff_out=be,
            **opts,
        )
        o_ret = out[0].to(q_orig_dtype) if gva_fp32_expand else out[0]
        if return_intermediate_states:
            h_ret = out[10].to(q_orig_dtype) if gva_fp32_expand else out[10]
            return o_ret, out[1], h_ret
        ctx._mode = "eager"
        ctx.gva_fp32_expand = gva_fp32_expand
        ctx.gva_heads = (H, HV)
        ctx.orig_dtypes = (q_orig_dtype, k_orig_dtype, v_orig_dtype)
        ctx.save_for_backward(q_run, k_run, v_run, g, beta, A_log, dt_bias, qh, kh, qr, kr, be, *out[2:11])
        ctx.opts = opts
        ctx.cu = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
        ctx.set_materialize_grads(False)
        return o_ret, out[1]

    @staticmethod
    def backward(ctx, do: Optional[torch.Tensor], dht: Optional[torch.Tensor]):
        mode = getattr(ctx, "_mode", "graph")
        if mode == "graph":
            from fla.ops.common.gate import fused_beta_sigmoid_bwd
            from fla.ops.kda.chunk_bwd import chunk_kda_bwd

            _trace("graph_kda_bwd")
            (
                q, q_rstd, k, k_rstd, v, g_cumsum, g_input, beta_raw, beta,
                A_log, dt_bias, Aqk, Akk, w, u, qg, kg, v_new, h,
                initial_state, cu_seqlens, chunk_indices, chunk_offsets,
            ) = ctx.saved_tensors
            if do is None:
                do_in = torch.zeros_like(v)
            else:
                do_in = do.float() if getattr(ctx, "promote_fp32", False) else do
            dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
                q=q,
                k=k,
                v=v,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                scale=ctx.scale,
                initial_state=initial_state,
                do=do_in,
                dht=dht,
                g=g_cumsum,
                g_org=g_input if ctx.use_gate_in_kernel else None,
                A_log=A_log,
                dt_bias=dt_bias,
                q_rstd=q_rstd if ctx.use_qk_l2norm_in_kernel else None,
                k_rstd=k_rstd if ctx.use_qk_l2norm_in_kernel else None,
                w=w,
                u=u,
                qg=qg,
                kg=kg,
                v_new=v_new,
                h=h,
                use_gate_in_kernel=ctx.use_gate_in_kernel,
                safe_gate=ctx.safe_gate,
                lower_bound=ctx.lower_bound,
                disable_recompute=ctx.disable_recompute,
                state_v_first=ctx.state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                chunk_size=ctx.chunk_size,
                cp_context=ctx.cp_context,
                use_graph=True,
                output_dtype=None,
            )
            if ctx.use_beta_sigmoid_in_kernel:
                db = fused_beta_sigmoid_bwd(
                    x=beta_raw, dy=db, scale=2.0 if ctx.allow_neg_eigval else 1.0
                )
            if dh0 is not None:
                dh0 = dh0.clone()
            return (
                dq.to(dtype=ctx.q_orig_dtype, copy=True),
                dk.to(dtype=ctx.k_orig_dtype, copy=True),
                dv.to(dtype=ctx.v_orig_dtype, copy=True),
                dg.to(dtype=ctx.g_orig_dtype),
                db.to(beta_raw),
                dA,
                dbias,
                None,
                dh0,
            ) + (None,) * 16

        if mode == "cp":
            from fla.ops.cp.chunk_delta_h import expand_h0

            _trace("cp_kda_bwd")
            (
                q, k, v, g, beta, A_log, dt_bias,
                q_hat, k_hat, q_rstd, k_rstd, beta_eff,
                gk, aqk, akk, w, qg, kg, v_new, h, initial_state_saved,
            ) = ctx.saved_tensors
            opts = ctx.opts
            cu_host = ctx.cu_host
            cp_context = ctx.cp_context
            chunk_size = opts["chunk_size"]
            scale = opts["scale"]
            state_v_first = opts["state_v_first"]
            use_gate_in_kernel = opts["use_gate_in_kernel"]
            safe_gate = opts["safe_gate"]
            lower_bound = -5.0 if opts["lower_bound"] is None else opts["lower_bound"]
            disable_recompute = opts["disable_recompute"]
            use_qk_l2norm = opts["use_qk_l2norm_in_kernel"]
            use_beta_sigmoid = opts["use_beta_sigmoid_in_kernel"]
            allow_neg_eigval = opts["allow_neg_eigval"]

            af = None if A_log is None else A_log.float().reshape(-1)
            bf = None if dt_bias is None else dt_bias.float().reshape(-1)
            ci_host = _canonical_chunk_indices(cu_host, chunk_size)
            initial_state = expand_h0(initial_state_saved, context=cp_context)

            do_bsnd = torch.zeros_like(v) if do is None else do.contiguous()
            do_bnsd = _to_bnsd(do_bsnd)
            q_bnsd = q_hat if q_hat is not None else _to_bnsd(q)
            k_bnsd = k_hat if k_hat is not None else _to_bnsd(k)
            v_bnsd = _to_bnsd(v)
            beta_bnsd = beta_eff if use_beta_sigmoid else _to_bnsd(beta)
            raw_g_bnsd = _to_bnsd(g)
            eff_safe_gate = bool(safe_gate and use_gate_in_kernel)

            if not disable_recompute:
                if use_gate_in_kernel:
                    gk, w, u, qg, kg = ac.npu_chunk_kda_bwd_recompute(
                        q_bnsd, k_bnsd, v_bnsd, raw_g_bnsd, beta_bnsd, akk,
                        chunk_size,
                        A_log=af,
                        dt_bias=bf,
                        cu_seqlens=cu_host,
                        chunk_indices=ci_host,
                        use_gate_in_kernel=True,
                        use_exp2=True,
                        lower_bound=lower_bound,
                        input_layout="BNSD",
                    )
                else:
                    _, w, u, qg, kg = ac.npu_chunk_kda_bwd_recompute(
                        q_bnsd, k_bnsd, v_bnsd, raw_g_bnsd, beta_bnsd, akk,
                        chunk_size,
                        cu_seqlens=cu_host,
                        chunk_indices=ci_host,
                        use_gate_in_kernel=False,
                        use_exp2=True,
                        lower_bound=lower_bound,
                        input_layout="BNSD",
                    )
                h, v_new, _ = ac.npu_chunk_fwd_h(
                    kg, w, u,
                    gk=gk,
                    initial_state=initial_state,
                    output_final_state=False,
                    chunk_size=chunk_size,
                    save_new_value=True,
                    cu_seqlens=cu_host,
                    chunk_indices=ci_host,
                    use_exp2=True,
                    state_v_first=False,
                )

            d_aqk, dv_local, dq_raw = ac.npu_chunk_kda_bwd_prepare(
                aqk, v_new, do_bnsd, h,
                scale=scale,
                layout="BNSD",
                chunk_size=chunk_size,
                state_v_first=False,
                cu_seqlens=cu_host,
                chunk_indices=ci_host,
            )

            dht_cp = _cp_bwd_pre_process(
                qg=qg,
                kg=kg,
                w=w,
                do_bnsd=do_bnsd,
                dv_local=dv_local,
                gk=gk,
                scale=scale,
                cu_host=cu_host,
                chunk_size=chunk_size,
                state_v_first=False,
                cp_context=cp_context,
            )

            if not use_gate_in_kernel:
                dq, dk, dv, db, dg, _, dA, dbias = ac.npu_chunk_kda_bwd(
                    q if q_hat is None else q_hat,
                    k if k_hat is None else k_hat,
                    v,
                    beta,
                    gk,
                    aqk,
                    akk,
                    w,
                    qg,
                    kg,
                    v_new,
                    h,
                    do_bsnd,
                    scale=scale,
                    raw_g=None,
                    A_log=None,
                    dt_bias=None,
                    initial_state=initial_state,
                    dht=dht_cp,
                    cu_seqlens=cu_host,
                    chunk_indices=ci_host,
                    chunk_size=chunk_size,
                    safe_gate=False,
                    lower_bound=lower_bound,
                    use_gate_in_kernel=False,
                    disable_recompute=True,
                    use_exp2=True,
                    state_v_first=False,
                    q_rstd=q_rstd if use_qk_l2norm else None,
                    k_rstd=k_rstd if use_qk_l2norm else None,
                    layout="BSND",
                    use_beta_sigmoid_in_kernel=use_beta_sigmoid,
                    allow_neg_eigval=allow_neg_eigval,
                    beta_eff=beta_eff if use_beta_sigmoid else None,
                )
                return (
                    dq,
                    dk,
                    dv,
                    dg,
                    db,
                    None,
                    None,
                    None,
                    None,
                ) + (None,) * 16

            dh, _, dv_scan = ac.npu_chunk_gated_delta_rule_bwd_dhu(
                qg, kg, w, do_bnsd, dv_local,
                scale, chunk_size,
                gK=gk,
                h0=None,
                dht=dht_cp,
                cu_seqlens=cu_host,
                chunk_indices=ci_host,
                use_exp2=True,
                transpose_state_layout=False,
            )

            hv = v_bnsd.shape[1]
            k_dim = q_bnsd.shape[-1]
            af_fin = af if af is not None else torch.zeros(hv, dtype=torch.float32, device=q.device)
            bf_fin = bf if bf is not None else torch.zeros(hv * k_dim, dtype=torch.float32, device=q.device)

            dq, dk, dv, db, dg, dA, dbias = ac.npu_chunk_kda_bwd_finalize(
                q_bnsd,
                k_bnsd,
                v_bnsd,
                gk,
                raw_g_bnsd,
                beta_bnsd,
                af_fin,
                bf_fin,
                akk,
                v_new,
                h,
                dh,
                dv_scan,
                d_aqk,
                dq_raw,
                scale=scale,
                lower_bound=lower_bound,
                chunk_size=chunk_size,
                safe_gate=eff_safe_gate,
                use_gate_in_kernel=use_gate_in_kernel,
                use_exp2=True,
                state_v_first=False,
                q_rstd=q_rstd if use_qk_l2norm else None,
                k_rstd=k_rstd if use_qk_l2norm else None,
                cu_seqlens=cu_host,
                chunk_indices=ci_host,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid,
                allow_neg_eigval=allow_neg_eigval,
                output_layout="BSND",
            )
            return (
                dq,
                dk,
                dv,
                dg,
                db,
                None if A_log is None else dA.view_as(A_log),
                None if dt_bias is None else dbias.view_as(dt_bias),
                None,
                None,
            ) + (None,) * 16

        # Eager backward
        _trace("eager_kda_bwd")
        (
            q, k, v, g, beta, a, bias, qh, kh, qr, kr, be,
            gk, aqk, akk, w, u, qg, kg, vn, h,
        ) = ctx.saved_tensors
        gva_fp32_expand = getattr(ctx, "gva_fp32_expand", False)
        if do is None:
            do_run = torch.zeros_like(v)
        else:
            do_run = do.float().contiguous() if gva_fp32_expand else do.contiguous()
        dq, dk, dv, db, dg, dh, da, dbias = ac.npu_chunk_kda_bwd(
            q if qh is None else qh,
            k if kh is None else kh,
            v,
            beta,
            gk,
            aqk,
            akk,
            w,
            qg,
            kg,
            vn,
            h,
            do_run,
            raw_g=g if ctx.opts["use_gate_in_kernel"] else None,
            dht=None if dht is None else dht.contiguous(),
            cu_seqlens=ctx.cu,
            q_rstd=qr,
            k_rstd=kr,
            beta_eff=be,
            **ctx.opts,
        )
        if gva_fp32_expand:
            H_orig, HV_orig = ctx.gva_heads
            q_dt, k_dt, v_dt = ctx.orig_dtypes
            g_rep = HV_orig // H_orig
            dq = dq.unflatten(2, (H_orig, g_rep)).sum(dim=3).to(q_dt)
            dk = dk.unflatten(2, (H_orig, g_rep)).sum(dim=3).to(k_dt)
            dv = dv.to(v_dt)
        return (
            dq,
            dk,
            dv,
            dg,
            db,
            None if a is None else da.view_as(a),
            None if bias is None else dbias.view_as(bias),
            None,
            dh if ctx.opts["initial_state"] is not None else None,
        ) + (None,) * 16


def install_fla_kda_adapter() -> bool:
    """Install the AscendC KDA/CP production adapter onto ``fla.ops.kda``."""
    global _ORIGINAL_CHUNK_FUNCTION, _INSTALLED_RECURRENT_ADAPTER
    if _ORIGINAL_CHUNK_FUNCTION is not None:
        return False

    _INSTALLED_RECURRENT_ADAPTER = bool(install_fla_recurrent_kda_adapter())
    chunk_mod = importlib.import_module("fla.ops.kda.chunk")
    _ORIGINAL_CHUNK_FUNCTION = chunk_mod.ChunkKDAFunction
    chunk_mod.ChunkKDAFunction = FlaNpuChunkKDAFunction
    return True


def remove_fla_kda_adapter() -> bool:
    """Restore upstream ``fla.ops.kda.chunk.ChunkKDAFunction``."""
    global _ORIGINAL_CHUNK_FUNCTION, _INSTALLED_RECURRENT_ADAPTER
    if _ORIGINAL_CHUNK_FUNCTION is None:
        return False
    chunk_mod = importlib.import_module("fla.ops.kda.chunk")
    if chunk_mod.ChunkKDAFunction is FlaNpuChunkKDAFunction:
        chunk_mod.ChunkKDAFunction = _ORIGINAL_CHUNK_FUNCTION
    _ORIGINAL_CHUNK_FUNCTION = None
    if _INSTALLED_RECURRENT_ADAPTER:
        remove_fla_recurrent_kda_adapter()
        _INSTALLED_RECURRENT_ADAPTER = False
    return True


def is_fla_kda_adapter_installed() -> bool:
    return _ORIGINAL_CHUNK_FUNCTION is not None
