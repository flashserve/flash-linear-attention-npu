# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Independent KDA forward native-launch example, compared with the ACLNN API."""
import atexit
import torch

__all__ = ["chunk_kda_fwd"]
atexit.register(torch.ops.ascend_ops._chunk_kda_fwd_clear_cache)
_architectures = {}

def _arch(q):
    device = q.device.index
    if device not in _architectures:
        _architectures[device] = torch.ops.ascend_ops._chunk_kda_fwd_arch(q)
    return _architectures[device]


def _metadata(cu_seqlens, chunk_indices, chunk_size):
    def host(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu":
                raise ValueError("sequence metadata must be on CPU")
            return value.to(torch.int64).flatten().contiguous()
        return torch.tensor(value, dtype=torch.int64).flatten()

    cu, ci = host(cu_seqlens), host(chunk_indices)
    if cu is not None and ci is None:
        boundaries = cu.tolist()
        ci = torch.tensor([
            item for seq, (begin, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))
            for chunk in range((end - begin + chunk_size - 1) // chunk_size)
            for item in (seq, chunk)
        ], dtype=torch.int64)
    return cu, ci


def chunk_kda_fwd(
    q, k, v, g, beta, scale, chunk_size=64, *, layout="BSND",
    initial_state=None, output_final_state=False, cu_seqlens=None,
    chunk_indices=None, safe_gate=False, lower_bound=-5.0,
    use_gate_in_kernel=False, A_log=None, dt_bias=None,
    disable_recompute=False, return_intermediate_states=False,
    state_v_first=False,
):
    """Independent direct launch; returns the same 12 slots as ACLNN KDA fwd.

    This example exposes C=64, K=V=128, BF16 QKV, exp2 gates, raw beta,
    and unnormalized Q/K. Saved intermediates use head-major layout.
    """
    cu, ci = _metadata(cu_seqlens, chunk_indices, chunk_size)
    return _kda_fwd(
        q, k, v, g, beta, A_log, dt_bias, initial_state, cu, ci,
        ("BSND", "BNSD", "TND", "NTD").index(layout), float(scale),
        chunk_size, safe_gate, -5.0 if lower_bound is None else lower_bound,
        use_gate_in_kernel, state_v_first, 1e-6, False, False, False, True,
        output_final_state, disable_recompute, return_intermediate_states,
        None, None, None, None, None, None,
    )


def _empty(like, shape, dtype=None):
    import torch
    return torch.empty(shape, dtype=dtype or like.dtype, device=like.device)


def _head(value, layout):
    if value is None:
        return None
    if value.ndim == 3:
        return (value.transpose(0, 1) if layout == 2 else value).unsqueeze(0).contiguous()
    return (value.transpose(1, 2) if layout in (0, 2) else value).contiguous()


def _chunks(cu, tokens, chunk):
    if cu is None:
        return (tokens + chunk - 1) // chunk
    boundaries = cu.tolist()
    return sum((b - a + chunk - 1) // chunk for a, b in zip(boundaries[:-1], boundaries[1:]))


def _seqs(cu, batch):
    return len(cu) - 1 if cu is not None else batch


def _fwd_h(k, w, u, g, gk, initial, cu, ci, h, vnew, final, chunk, exp2, svf, native_layout="BNSD"):
    import torch
    b, hk, t, kd = (k.shape[0], k.shape[2], k.shape[1], k.shape[3]) if native_layout == "BSND" else k.shape
    (hv, vd) = (u.shape[1], u.shape[-1])
    boundaries = cu.tolist() if cu is not None else []
    counts = [(y - x + chunk - 1) // chunk for x, y in zip(boundaries[:-1], boundaries[1:])]
    inputs = [k, w, u, g, gk, initial, cu, ci]
    torch.ops.ascend_ops._chunk_fwd_h_direct(inputs, [h, vnew, final if final is not None else _empty(k, (1,), torch.float32)], final is not None, chunk, True, exp2, svf, b, t, hk, hv, kd, vd, counts, native_layout)


def _kda_fwd(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale, chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative, exp2, final_requested, save, states_requested, qhat_out, khat_out, qr_out, kr_out, be_out, stream):
    import torch
    packed = q.ndim == 3
    b = 1 if packed else v.shape[0]
    head_axis = (1 if layout == 2 else 0) if packed else 2 if layout == 0 else 1
    token_axis = (0 if layout == 2 else 1) if packed else 1 if layout == 0 else 2
    (hv, t, vd) = (v.shape[head_axis], v.shape[token_axis], v.shape[-1])
    (kd, hk) = (q.shape[-1], q.shape[head_axis])
    nc = _chunks(cu, t, chunk)
    boundaries = cu.tolist() if cu is not None else []
    v2_scenario = q.dtype == torch.bfloat16 and kd == vd == 128 and (chunk == 64) and all(y > x for x, y in zip(boundaries[:-1], boundaries[1:]))
    use_v2 = v2_scenario and (epsilon != 1e-06 or norm or sigmoid or negative or (not exp2) or (hv * nc >= 4096))
    out = _empty(v, (t, hv, vd) if packed else (b, t, hv, vd))
    final = _empty(v, (_seqs(cu, b), hv, kd, vd), torch.float32) if final_requested else None
    gk = _empty(v, (b, hv, t, kd), torch.float32)
    (aqk, akk) = [_empty(v, (b, hv, t, chunk)) for _ in range(2)]
    # Prepare output_mode=3 does not write qg; keep only its required placeholder.
    (w, u, qg, kg, vn) = [
        _empty(v, (1,) if use_v2 and not save and i == 2 else
               (b, hv, t, kd if i in (0, 2, 3) else vd))
        for i in range(5)
    ]
    h = _empty(v, (b, nc, hv, kd, vd))
    if not use_v2:
        bh = ((beta.transpose(0, 1) if layout == 2 else beta).unsqueeze(0) if packed else beta.transpose(1, 2) if layout == 0 else beta).contiguous()
        fused_inputs = [_head(x, layout) for x in (q, k, v, g)] if packed else [q, k, v, g]
        state_in = initial.transpose(-1, -2).contiguous() if svf and initial is not None else initial
        split = _arch(q) == 3510 and nc > 1 and (cu is not None or t % chunk)
        state_out = _empty(v, (_seqs(cu, b), hv, kd, vd) if final_requested or split else (1,), torch.float32)
        (qgs, seed) = [_empty(v, (b, hv, t, vd) if split else (1,)) for _ in range(2)]
        if not save and (not split):
            (w, u, qg, kg, vn) = [_empty(v, (1,)) for _ in range(5)]
            if gate:
                gk = _empty(v, (1,), torch.float32)
            if not states_requested:
                h = _empty(v, (1,))
        outputs = [out.unsqueeze(0) if packed else out, state_out, gk, aqk, akk, w, u, qg, kg, vn, h, qgs, seed]
        stages = range(4) if split else (-1,)
        for stage in stages:
            torch.ops.ascend_ops._chunk_kda_fwd_direct([*fused_inputs, bh, alog, bias, state_in, cu, ci], outputs, 'BSND' if not packed and layout == 0 else 'BNSD', scale, chunk, safe, lower, gate, False, stage)
        if final is not None:
            final.copy_(state_out.transpose(-1, -2) if svf else state_out)
        if svf and (save or states_requested):
            h = h.transpose(-1, -2).contiguous()
    else:
        _fwd_v2(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale, chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative, exp2, out, final, gk, aqk, akk, w, u, qg, kg, vn, h, qhat_out, khat_out, qr_out, kr_out, be_out, save)
    head_output = lambda x: x.squeeze(0) if packed else x
    return (out, final, head_output(gk) if not gate or save else None, head_output(aqk), head_output(akk), *[head_output(x) if save else None for x in (w, u, qg, kg, vn)], head_output(h) if save or states_requested else None, initial)


def _fwd_v2(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale, chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative, exp2, out, final, gk, aqk, akk, w, u, qg, kg, vn, h, qhat_out, khat_out, qr_out, kr_out, be_out, save):
    import torch
    packed = q.ndim == 3
    (b, hv, t, kd) = gk.shape
    hk = q.shape[1 if layout in (0, 2) else 0] if packed else q.shape[2 if layout == 0 else 1]
    squeeze = lambda x: x.squeeze(0) if packed else x
    qgs = _empty(v, w.shape)
    mode = 2 if save or any((x is not None for x in (qhat_out, khat_out, qr_out, kr_out, be_out))) else 3
    qhat = qhat_out if qhat_out is not None else _empty(q, ((hk, t, kd) if packed else (b, hk, t, kd)) if mode == 2 else (1,))
    khat = khat_out if khat_out is not None else _empty(q, qhat.shape)
    qr = qr_out if qr_out is not None else _empty(q, ((hk, t) if packed else (b, hk, t)) if mode == 2 else (1,), torch.float32)
    kr = kr_out if kr_out is not None else _empty(q, qr.shape, torch.float32)
    be = be_out if be_out is not None else _empty(v, ((hv, t) if packed else (b, hv, t)) if mode == 2 else (1,), torch.float32)
    placeholder = lambda dtype: _empty(q, (1,), dtype)
    outputs = [squeeze(gk), squeeze(aqk), squeeze(akk), squeeze(w), squeeze(u), squeeze(qg) if mode == 2 else placeholder(q.dtype), squeeze(kg), squeeze(qgs), qhat if mode == 2 else placeholder(q.dtype), khat if mode == 2 else placeholder(q.dtype), qr if mode == 2 else placeholder(torch.float32), kr if mode == 2 else placeholder(torch.float32), be if mode == 2 else placeholder(torch.float32)]
    torch.ops.ascend_ops._chunk_kda_fwd_prepare_direct([q, k, v, g, beta, alog, bias, cu, ci], outputs, ('BSND', 'BNSD', 'TND', 'NTD')[layout], float(scale), chunk, epsilon, norm, gate, sigmoid, negative, safe, lower, exp2, mode)
    _fwd_h(kg, w, u, None, gk, initial, cu, ci, h, vn, final, chunk, exp2, svf)
    torch.ops.ascend_ops._chunk_kda_fwd_finalize_direct([squeeze(qgs), squeeze(aqk), vn, h, cu, ci], [out], 'TND' if packed else 'BSND', svf)
