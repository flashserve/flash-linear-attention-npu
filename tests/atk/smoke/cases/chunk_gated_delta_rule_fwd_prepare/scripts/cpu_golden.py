"""CPU / pure-PyTorch golden: L2norm(q/k) → gate/cumsum(g) → KKT+SolveTri → RecomputeWU.

Matches FLA ``ChunkGatedDeltaRuleFunction.forward`` through
``chunk_gated_delta_rule_fwd_intra`` (chunk.py ~282-284 then 52-80).

Math follows the **Triton** kernels (``exp2`` after ``* RCP_LN2``), not the NPU
``exp()`` path. No Triton / NPU dependency; runs on CPU.

Supports BSND / BNSD / TND / NTD. Compute uses FLA packed ``[B, T, H, ...]``
(``B=1`` + ``cu_seqlens`` for varlen).

- BSND ``q/k``: ``[B, T, H, K]``
- BNSD ``q/k``: ``[B, H, T, K]``
- TND  ``q/k``: ``[T, H, K]``
- NTD  ``q/k``: ``[H, T, K]``
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from layout import check_cu_seqlens, from_fla, normalize_layout, to_fla
else:
    from .layout import check_cu_seqlens, from_fla, normalize_layout, to_fla

# fla.ops.utils.constant.RCP_LN2  (1/ln2, FP32 hex 0x3FB8AA3B)
RCP_LN2 = 1.4426950216
L2NORM_EPS = 1e-6


def _compute(x: torch.Tensor) -> torch.Tensor:
    """FP32 control and genuine FP64 arithmetic on the same quantized input."""
    return x if x.dtype == torch.float64 else x.float()


def _repeat_k_for_gva(k: torch.Tensor, hv: int) -> torch.Tensor:
    """Broadcast key heads to value heads: ``[B, T, H, K] -> [B, T, HV, K]``."""
    h = k.shape[2]
    if hv == h:
        return k
    if hv % h != 0:
        raise ValueError(f"GVA requires HV % H == 0, got H={h}, HV={hv}")
    return k.repeat_interleave(hv // h, dim=2)


def _pad_time(x: torch.Tensor, pad: int, time_dim: int = 1) -> torch.Tensor:
    if pad <= 0:
        return x
    pads = [0, 0] * x.ndim
    idx = x.ndim - 1 - time_dim
    pads[2 * idx + 1] = pad
    return F.pad(x, pads)


def cpu_chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int,
    scale: float = RCP_LN2,
    reverse: bool = False,
) -> torch.Tensor:
    """Triton ``chunk_local_cumsum`` golden. ``g`` is ``[B, T, H]``.

    Forward:  ``out[t] = scale * sum_{s in chunk, s<=t} g[s]``
    Reverse:  ``out[t] = scale * sum_{s in chunk, s>=t} g[s]``
    """
    if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
        raise ValueError(f"chunk_size must be a power of two, got {chunk_size}")
    b, t, _h = g.shape
    bt = chunk_size
    pad = (bt - t % bt) % bt
    g_f = _pad_time(_compute(g), pad, time_dim=1)
    nt = g_f.shape[1] // bt
    chunks = g_f.reshape(b, nt, bt, g_f.shape[-1])
    work = chunks.flip(2) if reverse else chunks
    if work.dtype == torch.float64:
        out = work.cumsum(dim=2)
    else:
        # CPU torch.cumsum(float32) uses a wider accumulator. The control
        # explicitly rounds each addition to FP32; golden keeps FP64 above.
        accumulator = torch.zeros_like(work[:, :, 0])
        prefix = []
        for index in range(bt):
            accumulator = accumulator + work[:, :, index]
            prefix.append(accumulator)
        out = torch.stack(prefix, dim=2)
    if reverse:
        out = out.flip(2)
    return (out * scale).reshape(b, nt * bt, g_f.shape[-1])[:, :t]


def cpu_gdn_gate_chunk_cumsum(
    g: torch.Tensor,
    a_log: torch.Tensor,
    chunk_size: int,
    scale: float = RCP_LN2,
    dt_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton ``gdn_gate_chunk_cumsum`` golden.

    ``gate[t] = -exp(A_log) * softplus(g[t] + dt_bias)``
    then chunk-local cumsum with ``scale``.
    """
    x = _compute(g)
    if dt_bias is not None:
        x = x + _compute(dt_bias)
    gate = -_compute(a_log).exp() * F.softplus(x)
    return cpu_chunk_local_cumsum(gate, chunk_size=chunk_size, scale=scale)


def _cumsum_scale(use_exp2: bool) -> float:
    return RCP_LN2 if use_exp2 else 1.0


def _gate_exp(x: torch.Tensor, use_exp2: bool) -> torch.Tensor:
    return torch.exp2(x) if use_exp2 else torch.exp(x)


def cpu_chunk_kkt_solve(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    use_exp2: bool = True,
) -> torch.Tensor:
    """KKT + ``solve_tril`` golden: ``A = (I + L)^{-1}``.

    When ``use_exp2`` (FLA default), ``g`` is log2-space chunk cumsum
    (``* RCP_LN2``) and the triangle uses ``exp2``. Otherwise ``g`` is natural
    log-space and the triangle uses ``exp``::

        L[i, j] = beta[i] * <k[i], k[j]> * exp*(g[i] - g[j])   if i > j
        L[i, j] = 0                                              if i <= j

    Returns ``A`` of shape ``[B, T, HV, BT]`` in the input dtype.
    The low-precision control materializes the documented BF16 S5 boundary;
    the FP64 golden retains its full precision.
    """
    b, t, _h, _k = k.shape
    hv = beta.shape[2]
    bt = chunk_size
    pad = (bt - t % bt) % bt
    k_f = _pad_time(_repeat_k_for_gva(_compute(k), hv), pad, time_dim=1)
    g_f = _pad_time(_compute(g), pad, time_dim=1)
    beta_f = _pad_time(_compute(beta), pad, time_dim=1)
    t_pad = k_f.shape[1]
    nt = t_pad // bt

    k_c = k_f.reshape(b, nt, bt, hv, -1).permute(0, 3, 1, 2, 4)  # [B,HV,NT,BT,K]
    g_c = g_f.reshape(b, nt, bt, hv).permute(0, 3, 1, 2)
    beta_c = beta_f.reshape(b, nt, bt, hv).permute(0, 3, 1, 2)

    kkt = torch.matmul(k_c, k_c.transpose(-1, -2))
    tril = torch.tril(torch.ones(bt, bt, device=k.device, dtype=torch.bool), diagonal=-1)
    gdiff = g_c.unsqueeze(-1) - g_c.unsqueeze(-2)
    # Mask before exp so the upper triangle never overflows to inf.
    gate = _gate_exp(gdiff.masked_fill(~tril, 0.0), use_exp2)
    l_mat = kkt * gate * beta_c.unsqueeze(-1) * tril.to(kkt.dtype)

    eye = torch.eye(bt, device=k.device, dtype=k_f.dtype)
    a_c = torch.linalg.inv(eye + l_mat)
    a_out = a_c.permute(0, 2, 3, 1, 4).reshape(b, t_pad, hv, bt)
    return a_out[:, :t].to(k.dtype)


def cpu_recompute_w_u(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    use_exp2: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton ``recompute_w_u_fwd`` golden.

        u = A @ (v * beta)
        w = A @ (k * beta * exp*(g))
    """
    b, t, _h, k_dim = k.shape
    hv, v_dim = v.shape[2], v.shape[3]
    bt = a.shape[-1]
    pad = (bt - t % bt) % bt

    k_f = _pad_time(_repeat_k_for_gva(_compute(k), hv), pad, time_dim=1)
    v_f = _pad_time(_compute(v), pad, time_dim=1)
    beta_f = _pad_time(_compute(beta), pad, time_dim=1)
    g_f = _pad_time(_compute(g), pad, time_dim=1)
    a_f = _pad_time(_compute(a), pad, time_dim=1)
    t_pad = k_f.shape[1]
    nt = t_pad // bt

    a_c = a_f.reshape(b, nt, bt, hv, bt).permute(0, 3, 1, 2, 4)
    # S6 publishes BF16 Vb/Kbg for the S7 matrix products. Accumulation remains
    # FP32 in the control; FP64 inputs preserve the mathematical golden path.
    v_c = (v_f * beta_f.unsqueeze(-1)).to(v.dtype).to(v_f.dtype)
    v_c = v_c.reshape(b, nt, bt, hv, v_dim).permute(0, 3, 1, 2, 4)
    k_c = k_f * beta_f.unsqueeze(-1) * _gate_exp(g_f, use_exp2).unsqueeze(-1)
    k_c = k_c.to(k.dtype).to(k_f.dtype).reshape(b, nt, bt, hv, k_dim).permute(0, 3, 1, 2, 4)

    u = torch.matmul(a_c, v_c).permute(0, 2, 3, 1, 4).reshape(b, t_pad, hv, v_dim)[:, :t]
    w = torch.matmul(a_c, k_c).permute(0, 2, 3, 1, 4).reshape(b, t_pad, hv, k_dim)[:, :t]
    return w, u


def cpu_chunk_gated_delta_rule_fwd_intra(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_exp2: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton ``chunk_gated_delta_rule_fwd_intra`` golden. Returns ``(w, u, A)``.

    ``g`` must already be the chunk-local cumsum (log2 if ``use_exp2``).
    """
    a = cpu_chunk_kkt_solve(k, g, beta, chunk_size, use_exp2=use_exp2)
    w, u = cpu_recompute_w_u(k, v, beta, a, g, use_exp2=use_exp2)
    return w, u, a


def _apply_per_sequence(fn, tensors: tuple[torch.Tensor, ...], cu_seqlens: torch.Tensor, **kwargs):
    if tensors[0].shape[0] != 1:
        raise ValueError("cu_seqlens requires batch size 1")
    outs = []
    for i in range(len(cu_seqlens) - 1):
        s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        sliced = tuple(x[:, s:e] for x in tensors)
        outs.append(fn(*sliced, **kwargs))
    if isinstance(outs[0], torch.Tensor):
        return torch.cat(outs, dim=1)
    return tuple(torch.cat([o[j] for o in outs], dim=1) for j in range(len(outs[0])))


def cpu_l2norm_fwd(
    x: torch.Tensor,
    eps: float = L2NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton ``l2norm_fwd`` golden. Normalize along the last dim.

        rstd = 1 / sqrt(sum_k x_k^2 + eps)
        y    = x * rstd

    Returns ``(y, rstd)`` with ``y`` the same shape as ``x`` and
    ``rstd`` of shape ``x.shape[:-1]`` (fp32).
    """
    x_f = _compute(x)
    rstd = torch.rsqrt(x_f.square().sum(dim=-1) + eps)
    y = (x_f * rstd.unsqueeze(-1)).to(x.dtype)
    return y, rstd


def cpu_beta_sigmoid(beta: torch.Tensor, allow_neg_eigval: bool = False) -> torch.Tensor:
    """Triton ``fused_beta_sigmoid``: ``sigmoid(beta)`` or ``2 * sigmoid(beta)``."""
    scale = 2.0 if allow_neg_eigval else 1.0
    return scale * torch.sigmoid(_compute(beta))


@dataclass
class GdnL2normToRecomputeRef:
    """Outputs of the L2norm → Recompute segment."""

    q: torch.Tensor
    k: torch.Tensor
    q_rstd: torch.Tensor | None
    k_rstd: torch.Tensor | None
    g: torch.Tensor
    beta: torch.Tensor
    w: torch.Tensor
    u: torch.Tensor
    a: torch.Tensor


def cpu_chunk_gated_delta_rule_fwd_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_gate_in_kernel: bool = False,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    use_exp2: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cumsum(g) + intra. ``k`` must already be L2-normalized if that path is on.

    Prefer ``cpu_gdn_fwd_l2norm_to_recompute`` for the full operator span.
    """
    scale = _cumsum_scale(use_exp2)
    if use_gate_in_kernel:
        if a_log is None:
            raise ValueError("a_log is required when use_gate_in_kernel=True")

        def _gate_cumsum(g_s, **_kw):
            return cpu_gdn_gate_chunk_cumsum(
                g_s, a_log, chunk_size=chunk_size, scale=scale, dt_bias=dt_bias,
            )
    else:
        def _gate_cumsum(g_s, **_kw):
            return cpu_chunk_local_cumsum(g_s, chunk_size=chunk_size, scale=scale)

    if cu_seqlens is not None:
        g_cs = _apply_per_sequence(_gate_cumsum, (g,), cu_seqlens)

        def _intra(k_s, v_s, g_s, beta_s, **_kw):
            return cpu_chunk_gated_delta_rule_fwd_intra(
                k_s, v_s, g_s, beta_s, chunk_size=chunk_size, use_exp2=use_exp2,
            )

        w, u, a = _apply_per_sequence(_intra, (k, v, g_cs, beta), cu_seqlens)
        return g_cs, w, u, a

    g_cs = _gate_cumsum(g)
    w, u, a = cpu_chunk_gated_delta_rule_fwd_intra(
        k, v, g_cs, beta, chunk_size=chunk_size, use_exp2=use_exp2,
    )
    return g_cs, w, u, a


def cpu_gdn_fwd_l2norm_to_recompute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    layout: str = "bsnd",
    eps: float = L2NORM_EPS,
    use_exp2: bool = True,
) -> GdnL2normToRecomputeRef:
    """CPU golden from L2norm through RecomputeWU (not including fwd_h / fwd_o).

    Pipeline (same as FLA autograd forward up to ``fwd_intra``)::

        q, k  --l2norm-->  q̂, k̂          (if use_qk_l2norm_in_kernel)
        beta  --sigmoid--> β              (if use_beta_sigmoid_in_kernel)
        g     --cumsum---> G              (gate fused iff use_gate_in_kernel)
        k̂,v,G,β --KKT+SolveTri+WY--> w, u, A

    Args:
        q, k / v / g, beta: see ``layout``.
        layout: ``bsnd`` ``[B,T,H,D]``, ``bnsd`` ``[B,H,T,D]``,
            ``tnd`` ``[T,H,D]``, ``ntd`` ``[H,T,D]``.
            Gates (g/beta) drop the last D: BSND ``[B,T,H]``, BNSD ``[B,H,T]``,
            TND ``[T,H]``, NTD ``[H,T]``.
        cu_seqlens: packed offsets ``[N+1]``. Required for multi-sequence varlen.
            FLA compute uses B=1; TND/NTD are always packed.
        a_log / dt_bias: required when ``use_gate_in_kernel=True``, shape ``[HV]``.

    ``q`` is normalized for alignment with FLA; Recompute itself only consumes ``k̂``.
    """
    layout = normalize_layout(layout)
    q = to_fla(q, layout)
    k = to_fla(k, layout)
    v = to_fla(v, layout)
    g = to_fla(g, layout)
    beta = to_fla(beta, layout)
    if cu_seqlens is not None:
        check_cu_seqlens(q, cu_seqlens)

    q_rstd = k_rstd = None
    if use_qk_l2norm_in_kernel:
        q, q_rstd = cpu_l2norm_fwd(q, eps=eps)
        k, k_rstd = cpu_l2norm_fwd(k, eps=eps)

    if use_beta_sigmoid_in_kernel:
        beta = cpu_beta_sigmoid(beta, allow_neg_eigval=allow_neg_eigval)

    g_cs, w, u, a = cpu_chunk_gated_delta_rule_fwd_wy(
        k, v, g, beta,
        chunk_size=chunk_size,
        use_gate_in_kernel=use_gate_in_kernel,
        a_log=a_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        use_exp2=use_exp2,
    )
    return GdnL2normToRecomputeRef(
        q=from_fla(q, layout),
        k=from_fla(k, layout),
        q_rstd=from_fla(q_rstd, layout),
        k_rstd=from_fla(k_rstd, layout),
        g=from_fla(g_cs, layout),
        beta=from_fla(beta, layout),
        w=from_fla(w, layout),
        u=from_fla(u, layout),
        a=from_fla(a, layout),
    )
