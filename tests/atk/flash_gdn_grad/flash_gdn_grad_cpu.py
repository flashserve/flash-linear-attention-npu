#!/usr/bin/env python3
"""Independent CPU reference for FlashGdnGrad (chunk_size=32, ReWY + Gram-Free).

Provides two completely independent pure-CPU implementations:
1. `flash_gdn_grad_autograd_ref`: exact token-by-token recurrence differentiated
   by PyTorch FP64 autograd (ground-truth mathematical specification).
2. `flash_gdn_grad_rewy_cpu`: exact chunk_size=32 ReWY + Gram-Free backward
   algorithm matching our Ascend C kernel's computation graph, supporting both
   `disable_recompute=False` (with optional `Akk`/`Aqk`) and `disable_recompute=True`.

Running this module directly executes an exhaustive FP64 equivalence test suite
verifying that `flash_gdn_grad_rewy_cpu` agrees with `flash_gdn_grad_autograd_ref`
to ~1e-11 across layouts, GVA ratios, tail chunks, K!=V, switches, states, and
non-contiguous views.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

CHUNK_SIZE = 32
NORM_EPS = 1.0e-6


def _resolve_cu_seqlens(
    layout: str,
    q: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    cu_seqlens_cpu: Optional[Sequence[int]],
) -> tuple[list[int], int]:
    if layout == "TND":
        if cu_seqlens_cpu is not None:
            cu = [int(x) for x in cu_seqlens_cpu]
        elif cu_seqlens is not None:
            cu = [int(x) for x in cu_seqlens.detach().cpu().flatten().tolist()]
        else:
            raise ValueError("TND layout requires cu_seqlens or cu_seqlens_cpu")
        return cu, len(cu) - 1
    B = int(q.shape[0])
    T = int(q.shape[1] if layout == "BSND" else q.shape[2])
    return [i * T for i in range(B + 1)], B


def _to_seq_list(tensor: torch.Tensor, layout: str, cu: list[int], is_scalar: bool = False):
    """Extract per-sequence tensors in [L, H, D] (or [L, H] if is_scalar) FP64."""
    t = tensor.detach().to(torch.float64)
    if layout == "TND":
        return [t[cu[i] : cu[i + 1]] for i in range(len(cu) - 1)]
    if layout == "BSND":
        return [t[i] for i in range(t.shape[0])]
    if layout == "BNSD":
        if is_scalar:
            # [B, H, T] -> [B, T, H]
            t = t.transpose(1, 2)
        else:
            # [B, H, T, D] -> [B, T, H, D]
            t = t.transpose(1, 2)
        return [t[i] for i in range(t.shape[0])]
    raise ValueError(f"Unsupported layout: {layout}")


def _from_seq_list(seq_list: list[torch.Tensor], layout: str, dtype: torch.dtype, is_scalar: bool = False):
    if layout == "TND":
        out = torch.cat(seq_list, dim=0)
    elif layout == "BSND":
        out = torch.stack(seq_list, dim=0)
    elif layout == "BNSD":
        out = torch.stack(seq_list, dim=0).transpose(1, 2)
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return out.contiguous().to(dtype)


def _forward_cache_chunk32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[Sequence[int]] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    layout: str = "TND",
    compute_dtype: torch.dtype = torch.float64,
    cast_cache: bool = True,
):
    """Build chunk_size=32 forward cache matching FlashGdnGrad's disable_recompute ABI."""
    cu, n_seq = _resolve_cu_seqlens(layout, q, cu_seqlens, cu_seqlens_cpu)
    K = q.shape[-1]
    V = v.shape[-1]
    HK = q.shape[1] if layout in ("TND", "BNSD") else q.shape[2]
    HV = v.shape[1] if layout in ("TND", "BNSD") else v.shape[2]
    G_ratio = HV // HK
    scale_val = (K ** -0.5) if scale is None else float(scale)

    q_seqs = _to_seq_list(q, layout, cu)
    k_seqs = _to_seq_list(k, layout, cu)
    v_seqs = _to_seq_list(v, layout, cu)
    g_seqs = _to_seq_list(g, layout, cu, is_scalar=True)
    b_seqs = _to_seq_list(beta, layout, cu, is_scalar=True)

    a_log_f = None if A_log is None else A_log.detach().to(compute_dtype)
    bias_f = None if dt_bias is None else dt_bias.detach().to(compute_dtype)
    h0_f = (
        torch.zeros((n_seq, HV, K, V), dtype=compute_dtype)
        if initial_state is None
        else initial_state.detach().to(compute_dtype)
    )

    qg_seqs, kg_seqs, vn_seqs, gc_seqs, bs_seqs = [], [], [], [], []
    qr_seqs, kr_seqs, aqk_seqs, akk_seqs, cs_seqs = [], [], [], [], []

    for s_idx in range(n_seq):
        qs = q_seqs[s_idx].to(compute_dtype)  # [L, HK, K]
        ks = k_seqs[s_idx].to(compute_dtype)  # [L, HK, K]
        vs = v_seqs[s_idx].to(compute_dtype)  # [L, HV, V]
        gs = g_seqs[s_idx].to(compute_dtype)  # [L, HV]
        bs = b_seqs[s_idx].to(compute_dtype)  # [L, HV]
        L = qs.shape[0]
        nc = (L + CHUNK_SIZE - 1) // CHUNK_SIZE

        if use_qk_l2norm_in_kernel:
            q_rstd = torch.rsqrt((qs * qs).sum(dim=-1) + NORM_EPS)  # [L, HK]
            k_rstd = torch.rsqrt((ks * ks).sum(dim=-1) + NORM_EPS)
            q_hat = qs * q_rstd.unsqueeze(-1)
            k_hat = ks * k_rstd.unsqueeze(-1)
        else:
            q_rstd = torch.ones((L, HK), dtype=compute_dtype)
            k_rstd = torch.ones((L, HK), dtype=compute_dtype)
            q_hat = qs
            k_hat = ks

        if use_gate_in_kernel:
            x = gs if bias_f is None else gs + bias_f.unsqueeze(0)
            g_step = -torch.exp(a_log_f).unsqueeze(0) * F.softplus(x)
        else:
            g_step = gs

        if use_beta_sigmoid_in_kernel:
            beta_sig = torch.sigmoid(bs)
            beta_eff = beta_sig * (2.0 if allow_neg_eigval else 1.0)
        else:
            beta_sig = bs
            beta_eff = bs

        v_new = torch.zeros_like(vs)
        g_cs = torch.zeros_like(gs)
        aqk = torch.zeros((HV, L, CHUNK_SIZE), dtype=compute_dtype)
        akk = torch.zeros((HV, L, CHUNK_SIZE), dtype=compute_dtype)
        c_states = torch.zeros((nc, HV, K, V), dtype=compute_dtype)

        for hv in range(HV):
            hk = hv // G_ratio
            S = h0_f[s_idx, hv].clone()
            for c in range(nc):
                t0 = c * CHUNK_SIZE
                t1 = min(t0 + CHUNK_SIZE, L)
                m = t1 - t0
                c_states[c, hv] = S
                qc = q_hat[t0:t1, hk]  # [m, K]
                kc = k_hat[t0:t1, hk]  # [m, K]
                vc = vs[t0:t1, hv]  # [m, V]
                gc = torch.cumsum(g_step[t0:t1, hv], dim=0)  # [m]
                g_cs[t0:t1, hv] = gc
                bc = beta_eff[t0:t1, hv]  # [m]
                gamma = torch.exp(gc)
                g_last = gc[-1]
                lam = torch.exp(g_last)
                r = torch.exp(g_last - gc)

                idx = torch.arange(m)
                strict_mask = idx.unsqueeze(1) > idx.unsqueeze(0)
                le_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)
                decay = torch.exp((gc.unsqueeze(1) - gc.unsqueeze(0)).clamp(max=80.0))

                kk = kc @ kc.T
                L_mat = torch.where(strict_mask, bc.unsqueeze(1) * decay * kk, torch.zeros_like(kk))
                M_mat = torch.eye(m, dtype=compute_dtype) + L_mat
                A_mat = torch.linalg.solve_triangular(M_mat, torch.eye(m, dtype=compute_dtype), upper=False)
                akk[hv, t0:t1, :m] = A_mat

                qk = qc @ kc.T
                Cq = torch.where(le_mask, scale_val * decay * qk, torch.zeros_like(qk))
                aqk[hv, t0:t1, :m] = Cq

                rhs = bc.unsqueeze(1) * (vc - gamma.unsqueeze(1) * (kc @ S))
                R = A_mat @ rhs
                v_new[t0:t1, hv] = R
                S = lam * S + (r.unsqueeze(1) * kc).T @ R

        qg_seqs.append(q_hat)
        kg_seqs.append(k_hat)
        vn_seqs.append(v_new)
        gc_seqs.append(g_cs)
        bs_seqs.append(beta_sig)
        qr_seqs.append(q_rstd.T)  # [HK, L]
        kr_seqs.append(k_rstd.T)
        aqk_seqs.append(aqk)
        akk_seqs.append(akk)
        cs_seqs.append(c_states)

    if layout == "TND":
        q_rstd_out = torch.cat(qr_seqs, dim=1)
        k_rstd_out = torch.cat(kr_seqs, dim=1)
        aqk_out = torch.cat(aqk_seqs, dim=1)
        akk_out = torch.cat(akk_seqs, dim=1)
        cs_out = torch.cat(cs_seqs, dim=0)
    else:
        q_rstd_out = torch.stack(qr_seqs, dim=0)
        k_rstd_out = torch.stack(kr_seqs, dim=0)
        aqk_out = torch.stack(aqk_seqs, dim=0)
        akk_out = torch.stack(akk_seqs, dim=0)
        cs_out = torch.stack(cs_seqs, dim=0)

    return {
        "qg": _from_seq_list(qg_seqs, layout, q.dtype if cast_cache else compute_dtype),
        "kg": _from_seq_list(kg_seqs, layout, k.dtype if cast_cache else compute_dtype),
        "v_new": _from_seq_list(vn_seqs, layout, v.dtype if cast_cache else compute_dtype),
        "g_cumsum": _from_seq_list(gc_seqs, layout, torch.float32 if cast_cache else compute_dtype, is_scalar=True),
        "beta_sigmoid": _from_seq_list(bs_seqs, layout, torch.float32 if cast_cache else compute_dtype, is_scalar=True),
        "q_rstd": q_rstd_out.contiguous().to(torch.float32 if cast_cache else compute_dtype),
        "k_rstd": k_rstd_out.contiguous().to(torch.float32 if cast_cache else compute_dtype),
        "Aqk": aqk_out.contiguous().to(torch.bfloat16 if cast_cache else compute_dtype),
        "Akk": akk_out.contiguous().to(torch.bfloat16 if cast_cache else compute_dtype),
        "chunk_states": cs_out.contiguous().to(torch.float32 if cast_cache else compute_dtype),
    }


def flash_gdn_grad_autograd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: Optional[torch.Tensor] = None,
    *,
    initial_state: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[Sequence[int]] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    layout: str = "TND",
):
    """Exact token-by-token recurrence differentiated with FP64 autograd."""
    cu, n_seq = _resolve_cu_seqlens(layout, q, cu_seqlens, cu_seqlens_cpu)
    K = q.shape[-1]
    V = v.shape[-1]
    HK = q.shape[1] if layout in ("TND", "BNSD") else q.shape[2]
    HV = v.shape[1] if layout in ("TND", "BNSD") else v.shape[2]
    G_ratio = HV // HK
    scale_val = (K ** -0.5) if scale is None else float(scale)

    q_leaf = q.detach().to(torch.float64).requires_grad_(True)
    k_leaf = k.detach().to(torch.float64).requires_grad_(True)
    v_leaf = v.detach().to(torch.float64).requires_grad_(True)
    g_leaf = g.detach().to(torch.float64).requires_grad_(True)
    b_leaf = beta.detach().to(torch.float64).requires_grad_(True)
    h0_leaf = (
        None
        if initial_state is None
        else initial_state.detach().to(torch.float64).requires_grad_(True)
    )
    a_leaf = None if A_log is None else A_log.detach().to(torch.float64).requires_grad_(True)
    bias_leaf = None if dt_bias is None else dt_bias.detach().to(torch.float64).requires_grad_(True)

    def _split(t, is_scalar=False):
        if layout == "TND":
            return [t[cu[i] : cu[i + 1]] for i in range(n_seq)]
        if layout == "BSND":
            return [t[i] for i in range(n_seq)]
        if layout == "BNSD":
            t2 = t.transpose(1, 2)
            return [t2[i] for i in range(n_seq)]
        raise ValueError(layout)

    q_s = _split(q_leaf)
    k_s = _split(k_leaf)
    v_s = _split(v_leaf)
    g_s = _split(g_leaf, True)
    b_s = _split(b_leaf, True)
    do_s = _split(do.detach().to(torch.float64))
    dht_f = None if dht is None else dht.detach().to(torch.float64)

    loss = torch.zeros((), dtype=torch.float64)
    for s_idx in range(n_seq):
        qs, ks, vs, gs, bs, dos = q_s[s_idx], k_s[s_idx], v_s[s_idx], g_s[s_idx], b_s[s_idx], do_s[s_idx]
        L = qs.shape[0]
        if use_qk_l2norm_in_kernel:
            qs = qs * torch.rsqrt((qs * qs).sum(dim=-1, keepdim=True) + NORM_EPS)
            ks = ks * torch.rsqrt((ks * ks).sum(dim=-1, keepdim=True) + NORM_EPS)
        if use_gate_in_kernel:
            x = gs if bias_leaf is None else gs + bias_leaf.unsqueeze(0)
            g_step = -torch.exp(a_leaf).unsqueeze(0) * F.softplus(x)
        else:
            g_step = gs
        if use_beta_sigmoid_in_kernel:
            b_eff = torch.sigmoid(bs) * (2.0 if allow_neg_eigval else 1.0)
        else:
            b_eff = bs

        for hv in range(HV):
            hk = hv // G_ratio
            S = (
                torch.zeros((K, V), dtype=torch.float64)
                if h0_leaf is None
                else h0_leaf[s_idx, hv]
            )
            for t in range(L):
                S_dec = torch.exp(g_step[t, hv]) * S
                kt = ks[t, hk]
                vt = vs[t, hv]
                bt = b_eff[t, hv]
                pred = S_dec.T @ kt
                r = bt * (vt - pred)
                S = S_dec + torch.outer(kt, r)
                ot = scale_val * (S.T @ qs[t, hk])
                loss = loss + (ot * dos[t, hv]).sum()
            if dht_f is not None:
                loss = loss + (S * dht_f[s_idx, hv]).sum()

    grads_in = [q_leaf, k_leaf, v_leaf, g_leaf, b_leaf]
    if h0_leaf is not None:
        grads_in.append(h0_leaf)
    if use_gate_in_kernel and a_leaf is not None:
        grads_in.append(a_leaf)
    if use_gate_in_kernel and bias_leaf is not None:
        grads_in.append(bias_leaf)

    grads = torch.autograd.grad(loss, grads_in, allow_unused=True)
    idx = 0
    dq = grads[idx].contiguous(); idx += 1
    dk = grads[idx].contiguous(); idx += 1
    dv = grads[idx].contiguous(); idx += 1
    dg = grads[idx].contiguous(); idx += 1
    db = grads[idx].contiguous(); idx += 1
    dh0 = None
    if h0_leaf is not None:
        dh0 = grads[idx].contiguous() if grads[idx] is not None else torch.zeros_like(h0_leaf)
        idx += 1
    dA = None
    if use_gate_in_kernel and a_leaf is not None:
        dA = grads[idx].contiguous() if grads[idx] is not None else torch.zeros_like(a_leaf)
        idx += 1
    dBias = None
    if use_gate_in_kernel and bias_leaf is not None:
        dBias = grads[idx].contiguous() if grads[idx] is not None else torch.zeros_like(bias_leaf)
        idx += 1
    return dq, dk, dv, dh0, dg, db, dA, dBias


def flash_gdn_grad_rewy_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: Optional[torch.Tensor] = None,
    Aqk: Optional[torch.Tensor] = None,
    Akk: Optional[torch.Tensor] = None,
    metadata=None,
    *,
    initial_state: Optional[torch.Tensor] = None,
    chunk_states: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    qg: Optional[torch.Tensor] = None,
    kg: Optional[torch.Tensor] = None,
    g_cumsum: Optional[torch.Tensor] = None,
    q_rstd: Optional[torch.Tensor] = None,
    k_rstd: Optional[torch.Tensor] = None,
    beta_sigmoid: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[Sequence[int]] = None,
    seqused=None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    layout: str = "TND",
    compute_dtype: torch.dtype = torch.float64,
    cast_outputs: bool = True,
):
    """Chunk-32 ReWY + Gram-Free CPU reference matching the Ascend C kernel."""
    del metadata, w, u, seqused
    cu, n_seq = _resolve_cu_seqlens(layout, q, cu_seqlens, cu_seqlens_cpu)
    K = q.shape[-1]
    V = v.shape[-1]
    HK = q.shape[1] if layout in ("TND", "BNSD") else q.shape[2]
    HV = v.shape[1] if layout in ("TND", "BNSD") else v.shape[2]
    G_ratio = HV // HK
    scale_val = (K ** -0.5) if scale is None else float(scale)

    q_seqs = _to_seq_list(q, layout, cu)
    k_seqs = _to_seq_list(k, layout, cu)
    v_seqs = _to_seq_list(v, layout, cu)
    g_seqs = _to_seq_list(g, layout, cu, is_scalar=True)
    b_seqs = _to_seq_list(beta, layout, cu, is_scalar=True)
    do_seqs = _to_seq_list(do, layout, cu)

    a_log_f = None if A_log is None else A_log.detach().to(compute_dtype)
    bias_f = None if dt_bias is None else dt_bias.detach().to(compute_dtype)
    h0_f = None if initial_state is None else initial_state.detach().to(compute_dtype)
    dht_f = None if dht is None else dht.detach().to(compute_dtype)

    # Optional cache extraction
    qg_seqs = None if qg is None else _to_seq_list(qg, layout, cu)
    kg_seqs = None if kg is None else _to_seq_list(kg, layout, cu)
    vn_seqs = None if v_new is None else _to_seq_list(v_new, layout, cu)
    gc_seqs = None if g_cumsum is None else _to_seq_list(g_cumsum, layout, cu, is_scalar=True)
    bs_seqs = None if beta_sigmoid is None else _to_seq_list(beta_sigmoid, layout, cu, is_scalar=True)

    def _slice_htc(t: Optional[torch.Tensor], s_idx: int):
        if t is None:
            return None
        tf = t.detach().to(compute_dtype)
        if layout == "TND":
            return tf[:, cu[s_idx] : cu[s_idx + 1], :]  # [HV, L, 32]
        return tf[s_idx]  # [HV, L, 32]

    def _slice_rstd(t: Optional[torch.Tensor], s_idx: int):
        if t is None:
            return None
        tf = t.detach().to(compute_dtype)
        if layout == "TND":
            return tf[:, cu[s_idx] : cu[s_idx + 1]].T  # [L, HK]
        return tf[s_idx].T  # [L, HK]

    def _slice_cstates(t: Optional[torch.Tensor], s_idx: int, chunk_offset: int, nc: int):
        if t is None:
            return None
        tf = t.detach().to(compute_dtype)
        if layout == "TND":
            return tf[chunk_offset : chunk_offset + nc]  # [nc, HV, K, V]
        return tf[s_idx]  # [nc, HV, K, V]

    dq_seqs, dk_seqs, dv_seqs, dg_seqs, db_seqs = [], [], [], [], []
    dh0_out = torch.zeros((n_seq, HV, K, V), dtype=compute_dtype) if h0_f is not None else None
    dA_out = torch.zeros((HV,), dtype=compute_dtype) if (use_gate_in_kernel and a_log_f is not None) else None
    dBias_out = torch.zeros((HV,), dtype=compute_dtype) if (use_gate_in_kernel and bias_f is not None) else None

    chunk_offset = 0
    for s_idx in range(n_seq):
        qs = q_seqs[s_idx].to(compute_dtype)
        ks = k_seqs[s_idx].to(compute_dtype)
        vs = v_seqs[s_idx].to(compute_dtype)
        gs = g_seqs[s_idx].to(compute_dtype)
        bs = b_seqs[s_idx].to(compute_dtype)
        dos = do_seqs[s_idx].to(compute_dtype)
        L = qs.shape[0]
        nc = (L + CHUNK_SIZE - 1) // CHUNK_SIZE

        dq_s = torch.zeros((L, HK, K), dtype=compute_dtype)
        dk_s = torch.zeros((L, HK, K), dtype=compute_dtype)
        dv_s = torch.zeros((L, HV, V), dtype=compute_dtype)
        dg_s = torch.zeros((L, HV), dtype=compute_dtype)
        db_s = torch.zeros((L, HV), dtype=compute_dtype)

        if L == 0:
            if dh0_out is not None and dht_f is not None:
                dh0_out[s_idx] = dht_f[s_idx]
            dq_seqs.append(dq_s)
            dk_seqs.append(dk_s)
            dv_seqs.append(dv_s)
            dg_seqs.append(dg_s)
            db_seqs.append(db_s)
            continue

        akk_s = _slice_htc(Akk, s_idx)
        aqk_s = _slice_htc(Aqk, s_idx)
        cs_s = _slice_cstates(chunk_states, s_idx, chunk_offset, nc)
        chunk_offset += nc

        if disable_recompute:
            q_hat = qg_seqs[s_idx].to(compute_dtype)
            k_hat = kg_seqs[s_idx].to(compute_dtype)
            qr_s = _slice_rstd(q_rstd, s_idx) if use_qk_l2norm_in_kernel else torch.ones((L, HK), dtype=compute_dtype)
            kr_s = _slice_rstd(k_rstd, s_idx) if use_qk_l2norm_in_kernel else torch.ones((L, HK), dtype=compute_dtype)
        else:
            if use_qk_l2norm_in_kernel:
                qr_s = torch.rsqrt((qs * qs).sum(dim=-1) + NORM_EPS)
                kr_s = torch.rsqrt((ks * ks).sum(dim=-1) + NORM_EPS)
                q_hat = qs * qr_s.unsqueeze(-1)
                k_hat = ks * kr_s.unsqueeze(-1)
            else:
                qr_s = torch.ones((L, HK), dtype=compute_dtype)
                kr_s = torch.ones((L, HK), dtype=compute_dtype)
                q_hat = qs
                k_hat = ks

        # Gate & beta activation + derivatives
        if use_gate_in_kernel:
            x = gs if bias_f is None else gs + bias_f.unsqueeze(0)
            rate = -torch.exp(a_log_f).unsqueeze(0)
            g_step = rate * F.softplus(x)
            dg_gate = rate * torch.sigmoid(x)
        else:
            g_step = gs
            dg_gate = torch.ones_like(gs)

        if use_beta_sigmoid_in_kernel:
            b_sig = bs_seqs[s_idx].to(compute_dtype) if disable_recompute else torch.sigmoid(bs)
            factor = 2.0 if allow_neg_eigval else 1.0
            beta_eff = b_sig * factor
            db_act = factor * b_sig * (1.0 - b_sig)
        else:
            beta_eff = bs_seqs[s_idx].to(compute_dtype) if disable_recompute else bs
            db_act = torch.ones_like(bs)

        # Head-grouped loop: (seq, hk) owns all G value heads deterministically
        for hk in range(HK):
            for g_i in range(G_ratio):
                hv = hk * G_ratio + g_i
                # Pass 1: prepare chunk states S_list, R_list, A_list, gc_list
                S_list = []
                R_list = []
                A_list = []
                gc_list = []
                S = (
                    torch.zeros((K, V), dtype=compute_dtype)
                    if h0_f is None
                    else h0_f[s_idx, hv].clone()
                )
                for c in range(nc):
                    t0 = c * CHUNK_SIZE
                    t1 = min(t0 + CHUNK_SIZE, L)
                    m = t1 - t0
                    kc = k_hat[t0:t1, hk]
                    vc = vs[t0:t1, hv]
                    bc = beta_eff[t0:t1, hv]
                    if disable_recompute:
                        gc = gc_seqs[s_idx][t0:t1, hv].to(compute_dtype)
                    else:
                        gc = torch.cumsum(g_step[t0:t1, hv], dim=0)
                    gc_list.append(gc)
                    gamma = torch.exp(gc)
                    g_last = gc[-1]
                    lam = torch.exp(g_last)
                    r = torch.exp(g_last - gc)

                    if akk_s is not None:
                        A_mat = akk_s[hv, t0:t1, :m]
                    else:
                        idx = torch.arange(m)
                        strict_mask = idx.unsqueeze(1) > idx.unsqueeze(0)
                        decay = torch.exp((gc.unsqueeze(1) - gc.unsqueeze(0)).clamp(max=80.0))
                        kk = kc @ kc.T
                        L_mat = torch.where(strict_mask, bc.unsqueeze(1) * decay * kk, torch.zeros_like(kk))
                        # Exact forward substitution: (I + L) A = I => A[row, :row] = -L[row, :row] @ A[:row, :row]
                        A_mat = torch.eye(m, dtype=compute_dtype)
                        for row in range(1, m):
                            A_mat[row, :row] = -(L_mat[row, :row].unsqueeze(0) @ A_mat[:row, :row]).squeeze(0)
                    A_list.append(A_mat)

                    if disable_recompute:
                        S_list.append(cs_s[c, hv])
                        R_list.append(vn_seqs[s_idx][t0:t1, hv].to(compute_dtype))
                    else:
                        S_list.append(S)
                        rhs = bc.unsqueeze(1) * (vc - gamma.unsqueeze(1) * (kc @ S))
                        R = A_mat @ rhs
                        R_list.append(R)
                        S = lam * S + (r.unsqueeze(1) * kc).T @ R

                # Pass 2: reverse ReWY + Gram-Free backward scan
                dH = (
                    torch.zeros((K, V), dtype=compute_dtype)
                    if dht_f is None
                    else dht_f[s_idx, hv].clone()
                )
                for c in range(nc - 1, -1, -1):
                    t0 = c * CHUNK_SIZE
                    t1 = min(t0 + CHUNK_SIZE, L)
                    m = t1 - t0
                    qc = q_hat[t0:t1, hk]
                    kc = k_hat[t0:t1, hk]
                    vc = vs[t0:t1, hv]
                    doc = dos[t0:t1, hv]
                    bc = beta_eff[t0:t1, hv]
                    gc = gc_list[c]
                    S_c = S_list[c]
                    R_c = R_list[c]
                    A_c = A_list[c]

                    gamma = torch.exp(gc)
                    g_last = gc[-1]
                    lam = torch.exp(g_last)
                    r = torch.exp(g_last - gc)
                    idx = torch.arange(m)
                    strict_mask = idx.unsqueeze(1) > idx.unsqueeze(0)
                    le_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)
                    decay = torch.exp((gc.unsqueeze(1) - gc.unsqueeze(0)).clamp(max=80.0))

                    # C_q
                    if aqk_s is not None:
                        Cq = aqk_s[hv, t0:t1, :m]
                    else:
                        Cq = torch.where(le_mask, scale_val * decay * (qc @ kc.T), torch.zeros((m, m), dtype=compute_dtype))

                    # dR = Cq^T @ dO + (r * k) @ dH
                    dR = Cq.T @ doc + r.unsqueeze(1) * (kc @ dH)

                    # ReWY Core (3 products: A^T @ dR, P @ S^T, P @ R^T)
                    P = A_c.T @ dR
                    dv_s[t0:t1, hv] = bc.unsqueeze(1) * P
                    db_write = (vc * P).sum(dim=-1)

                    PS_T = P @ S_c.T  # -E_dir
                    PR_T = P @ R_c.T
                    Gamma_k = torch.where(strict_mask, (-PR_T) * decay, torch.zeros_like(PR_T))

                    # Output path pairwise & state-direct
                    dO_R_T = doc @ R_c.T
                    Gamma_q = torch.where(le_mask, scale_val * dO_R_T * decay, torch.zeros_like(dO_R_T))
                    dO_S_T = doc @ S_c.T
                    R_dH_T = R_c @ dH.T

                    # Intra contractions
                    A_Q = Gamma_q @ kc
                    B_Q = Gamma_q.T @ qc
                    A_K = Gamma_k @ kc
                    B_K = Gamma_k.T @ (bc.unsqueeze(1) * kc)

                    dq_hat = (scale_val * gamma).unsqueeze(1) * dO_S_T + A_Q
                    dk_hat = (
                        -(bc * gamma).unsqueeze(1) * PS_T
                        + r.unsqueeze(1) * R_dH_T
                        + B_Q
                        + bc.unsqueeze(1) * A_K
                        + B_K
                    )

                    # Gram-free beta & scalar gate gradients (ReWY Appendix B.3)
                    b_erase = -gamma * (kc * PS_T).sum(dim=-1) + (kc * A_K).sum(dim=-1)
                    dbeta_eff = db_write + b_erase
                    db_s[t0:t1, hv] = dbeta_eff * db_act[t0:t1, hv]

                    G_local = (dq_hat * qc).sum(dim=-1) - (dk_hat * kc).sum(dim=-1) + 2.0 * bc * b_erase
                    state_dot = lam * (S_c * dH).sum()
                    key_end = (r * (kc * R_dH_T).sum(dim=-1)).sum()
                    G_local[-1] = G_local[-1] + state_dot + key_end
                    dg_step = torch.flip(torch.cumsum(torch.flip(G_local, dims=[0]), dim=0), dims=[0])

                    dg_chunk = dg_step * dg_gate[t0:t1, hv]
                    dg_s[t0:t1, hv] = dg_chunk
                    if dA_out is not None:
                        dA_out[hv] = dA_out[hv] + (dg_step * g_step[t0:t1, hv]).sum()
                    if dBias_out is not None:
                        dBias_out[hv] = dBias_out[hv] + dg_chunk.sum()

                    # L2Norm backward chain rule + deterministic GVA accumulation
                    if use_qk_l2norm_in_kernel:
                        dq_c = (dq_hat - qc * (qc * dq_hat).sum(dim=-1, keepdim=True)) * qr_s[t0:t1, hk].unsqueeze(-1)
                        dk_c = (dk_hat - kc * (kc * dk_hat).sum(dim=-1, keepdim=True)) * kr_s[t0:t1, hk].unsqueeze(-1)
                    else:
                        dq_c = dq_hat
                        dk_c = dk_hat
                    dq_s[t0:t1, hk] = dq_s[t0:t1, hk] + dq_c
                    dk_s[t0:t1, hk] = dk_s[t0:t1, hk] + dk_c

                    # Reverse state update: dH = lam * dH + Qg^T @ dO - E^T @ P
                    Qg = (scale_val * gamma).unsqueeze(1) * qc
                    Ec = (bc * gamma).unsqueeze(1) * kc
                    dH = lam * dH + Qg.T @ doc - Ec.T @ P

                if dh0_out is not None:
                    dh0_out[s_idx, hv] = dH

        dq_seqs.append(dq_s)
        dk_seqs.append(dk_s)
        dv_seqs.append(dv_s)
        dg_seqs.append(dg_s)
        db_seqs.append(db_s)

    out_q_dtype = q.dtype if cast_outputs else compute_dtype
    out_v_dtype = v.dtype if cast_outputs else compute_dtype
    out_g_dtype = g.dtype if cast_outputs else compute_dtype
    out_b_dtype = beta.dtype if cast_outputs else compute_dtype
    out_s_dtype = torch.float32 if cast_outputs else compute_dtype

    return (
        _from_seq_list(dq_seqs, layout, out_q_dtype),
        _from_seq_list(dk_seqs, layout, out_q_dtype),
        _from_seq_list(dv_seqs, layout, out_v_dtype),
        None if dh0_out is None else dh0_out.contiguous().to(out_s_dtype),
        _from_seq_list(dg_seqs, layout, out_g_dtype, is_scalar=True),
        _from_seq_list(db_seqs, layout, out_b_dtype, is_scalar=True),
        None if dA_out is None else dA_out.contiguous().to(out_s_dtype),
        None if dBias_out is None else dBias_out.contiguous().to(out_s_dtype),
    )


def _run_fp64_equivalence_suite():
    torch.manual_seed(20261223)
    cases = [
        # (name, layout, B, HK, HV, T, K, V, cu, l2, gate, bsig, neg, h0, dht, a_log, bias, dis_rec, pass_akk)
        ("tnd_all_on_tail_g2", "TND", 1, 2, 4, 65, 32, 48, [0, 17, 65], True, True, True, False, True, True, True, True, False, False),
        ("tnd_neg_eigval_g3", "TND", 1, 2, 6, 49, 64, 32, [0, 1, 33, 49], True, True, True, True, True, True, True, False, False, True),
        ("bsnd_all_off_g2", "BSND", 2, 2, 4, 64, 128, 128, None, False, False, False, False, False, False, False, False, False, False),
        ("bnsd_disable_recompute", "BNSD", 2, 2, 4, 50, 48, 64, None, True, True, True, True, True, True, True, True, True, True),
        ("tnd_disable_recompute_empty_seq", "TND", 1, 1, 2, 40, 16, 16, [0, 0, 40], True, False, True, False, True, True, False, False, True, True),
        ("bsnd_k16_v128_noncontig", "BSND", 1, 1, 4, 35, 16, 128, None, True, True, True, False, True, False, True, True, False, False),
    ]
    names = ("dq", "dk", "dv", "dh0", "dg", "dbeta", "dA_log", "dBias")
    for cfg in cases:
        (name, layout, B, HK, HV, T, K, V, cu, l2, gate, bsig, neg, with_h0, with_dht, with_a, with_bias, dis_rec, pass_akk) = cfg
        n_seq = len(cu) - 1 if cu is not None else B
        if layout == "TND":
            q = torch.randn(T, HK, K, dtype=torch.float64) * 0.2
            k = torch.randn(T, HK, K, dtype=torch.float64) * 0.2
            v = torch.randn(T, HV, V, dtype=torch.float64) * 0.2
            do = torch.randn(T, HV, V, dtype=torch.float64) * 0.2
            g = (torch.randn(T, HV, dtype=torch.float64) * 0.3) if gate else -(torch.rand(T, HV, dtype=torch.float64) * 0.05 + 0.005)
            beta = torch.randn(T, HV, dtype=torch.float64) * 0.5 if bsig else (torch.rand(T, HV, dtype=torch.float64) * 0.6 + 0.1)
        elif layout == "BSND":
            q = torch.randn(B, T, HK, K, dtype=torch.float64) * 0.2
            k = torch.randn(B, T, HK, K, dtype=torch.float64) * 0.2
            v = torch.randn(B, T, HV, V, dtype=torch.float64) * 0.2
            do = torch.randn(B, T, HV, V, dtype=torch.float64) * 0.2
            g = (torch.randn(B, T, HV, dtype=torch.float64) * 0.3) if gate else -(torch.rand(B, T, HV, dtype=torch.float64) * 0.05 + 0.005)
            beta = torch.randn(B, T, HV, dtype=torch.float64) * 0.5 if bsig else (torch.rand(B, T, HV, dtype=torch.float64) * 0.6 + 0.1)
        else:
            q = torch.randn(B, HK, T, K, dtype=torch.float64) * 0.2
            k = torch.randn(B, HK, T, K, dtype=torch.float64) * 0.2
            v = torch.randn(B, HV, T, V, dtype=torch.float64) * 0.2
            do = torch.randn(B, HV, T, V, dtype=torch.float64) * 0.2
            g = (torch.randn(B, HV, T, dtype=torch.float64) * 0.3) if gate else -(torch.rand(B, HV, T, dtype=torch.float64) * 0.05 + 0.005)
            beta = torch.randn(B, HV, T, dtype=torch.float64) * 0.5 if bsig else (torch.rand(B, HV, T, dtype=torch.float64) * 0.6 + 0.1)

        if "noncontig" in name:
            # Non-contiguous last axis view
            q = torch.stack([q, torch.zeros_like(q)], dim=-1)[..., 0]
            k = torch.stack([k, torch.zeros_like(k)], dim=-1)[..., 0]
            v = torch.stack([v, torch.zeros_like(v)], dim=-1)[..., 0]
            assert q.stride(-1) == 2

        h0 = torch.randn(n_seq, HV, K, V, dtype=torch.float64) * 0.1 if with_h0 else None
        dht = torch.randn(n_seq, HV, K, V, dtype=torch.float64) * 0.1 if with_dht else None
        A_log = torch.randn(HV, dtype=torch.float64) * 0.2 - 2.0 if (gate and with_a) else None
        dt_bias = torch.randn(HV, dtype=torch.float64) * 0.2 if (gate and with_bias) else None

        ref = flash_gdn_grad_autograd_ref(
            q, k, v, g, beta, do, dht,
            initial_state=h0, A_log=A_log, dt_bias=dt_bias,
            cu_seqlens_cpu=cu,
            use_qk_l2norm_in_kernel=l2, use_gate_in_kernel=gate,
            use_beta_sigmoid_in_kernel=bsig, allow_neg_eigval=neg, layout=layout,
        )
        cache_kw = {}
        if dis_rec or pass_akk:
            cache = _forward_cache_chunk32(
                q, k, v, g, beta,
                initial_state=h0, A_log=A_log, dt_bias=dt_bias,
                cu_seqlens_cpu=cu,
                use_qk_l2norm_in_kernel=l2, use_gate_in_kernel=gate,
                use_beta_sigmoid_in_kernel=bsig, allow_neg_eigval=neg,
                layout=layout, compute_dtype=torch.float64, cast_cache=False,
            )
            if dis_rec:
                cache_kw.update(
                    Akk=cache["Akk"], Aqk=cache["Aqk"],
                    chunk_states=cache["chunk_states"], v_new=cache["v_new"],
                    qg=cache["qg"], kg=cache["kg"], g_cumsum=cache["g_cumsum"],
                    q_rstd=cache["q_rstd"], k_rstd=cache["k_rstd"],
                    beta_sigmoid=cache["beta_sigmoid"],
                )
            elif pass_akk:
                cache_kw["Akk"] = cache["Akk"]

        got = flash_gdn_grad_rewy_cpu(
            q, k, v, g, beta, do, dht,
            initial_state=h0, A_log=A_log, dt_bias=dt_bias,
            cu_seqlens_cpu=cu,
            use_qk_l2norm_in_kernel=l2, use_gate_in_kernel=gate,
            use_beta_sigmoid_in_kernel=bsig, allow_neg_eigval=neg,
            disable_recompute=dis_rec, layout=layout,
            compute_dtype=torch.float64, cast_outputs=False,
            **cache_kw,
        )
        max_err = 0.0
        for gname, r_t, g_t in zip(names, ref, got):
            if r_t is None:
                assert g_t is None, f"{name} {gname} expected None"
            else:
                err = (r_t - g_t).abs().max().item()
                max_err = max(max_err, err)
                assert err < 1e-10, f"{name} {gname} mismatch: max_abs={err}"
        print(f"[PASS] {name:34s} max_abs_err = {max_err:.3e}")


if __name__ == "__main__":
    _run_fp64_equivalence_suite()
