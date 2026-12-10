# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Independent <<<>>> examples; public fla_npu dispatch is unchanged."""
import atexit

import torch


# Release NPU cache owners while torch_npu is still initialized.
atexit.register(torch.ops.ascend_ops._chunk_clear_direct_cache)
_architectures = {}


def _arch(q):
    device = q.device.index
    if device not in _architectures:
        _architectures[device] = torch.ops.ascend_ops._chunk_direct_arch(q)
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
        ci = torch.tensor([
            item for seq, (begin, end) in enumerate(zip(cu[:-1], cu[1:]))
            for chunk in range((int(end) - int(begin) + chunk_size - 1) // chunk_size)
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


def chunk_kda_bwd(
    q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o, scale, *,
    raw_g, A_log, dt_bias=None, cu_seqlens=None, chunk_indices=None,
    chunk_size=64, safe_gate=True, lower_bound=-5.0,
    use_gate_in_kernel=True, layout="BNSD",
):
    """Saved-forward KDA backward; returns dq,dk,dv,dbeta,dg,None,dA,dbias."""
    from ._chunk_kda import bwd

    cu, ci = _metadata(cu_seqlens, chunk_indices, chunk_size)
    return bwd(
        q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o,
        raw_g, A_log, dt_bias, cu, ci, float(scale), chunk_size, safe_gate,
        use_gate_in_kernel, -5.0 if lower_bound is None else lower_bound,
        True, True, False, True, None, None, None,
        ("BSND", "BNSD", "TND", "NTD").index(layout), False, False, None,
    )


def chunk_gdn_fwd(
    q, k, v, g, beta, *, scale=None, chunk_size=64, layout="BNSD",
    initial_state=None, output_final_state=False, cu_seqlens=None,
    chunk_indices=None, use_exp2=False, disable_recompute=True,
    return_intermediate_states=False, state_v_first=False,
):
    """Independent GDN forward; returns the same 10 slots as ACLNN."""
    cu, ci = _metadata(cu_seqlens, chunk_indices, chunk_size)
    return _gdn_fwd(
        q, k, v, g, beta, initial_state, cu, ci,
        ("BSND", "BNSD").index(layout),
        q.shape[-1] ** -0.5 if scale is None else float(scale), chunk_size,
        use_exp2, False, False, False, disable_recompute,
        output_final_state, return_intermediate_states, state_v_first, None,
    )


def chunk_gdn_bwd(
    q, k, v, g, beta, A, d_o, scale, *, chunk_size=64, layout="BNSD",
    initial_state=None, dht=None, cu_seqlens=None, chunk_indices=None,
    use_exp2=False, state_v_first=False,
):
    """Independent GDN backward; returns the same 8 slots as ACLNN."""
    cu, ci = _metadata(cu_seqlens, chunk_indices, chunk_size)
    return _gdn_bwd(
        q, k, v, g, beta, A, d_o, initial_state, dht,
        None, None, None, None, None, cu, ci,
        ("BSND", "BNSD").index(layout), float(scale), chunk_size,
        use_exp2, False, False, False, state_v_first, None,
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

def _model(value, layout, packed=False):
    if packed:
        value = value.squeeze(0)
        return value.transpose(0, 1).contiguous() if layout == 2 else value
    return value.transpose(1, 2).contiguous() if layout in (0, 2) else value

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

def _dhu(q, k, w, do, dv, g, gk, initial, dht, cu, ci, dh, dh0, dv2, scale, chunk, exp2, svf, native_layout="BNSD"):
    dh0_arg = dh0 if dh0 is not None else _empty(q, (_seqs(cu, q.shape[0]), w.shape[1], q.shape[-1], dv.shape[-1]))
    torch.ops.ascend_ops._chunk_dhu_direct([q, k, w, do, dv, g, gk, initial, dht, cu, ci], [dh, dh0_arg, dv2], scale, chunk, exp2, svf, native_layout)

def _gdn_fwd(q, k, v, g, beta, initial, cu, ci, layout, scale, chunk, exp2, norm, sigmoid, negative, save, final_requested, states_requested, svf, stream):
    import torch
    (qh, kh, vh) = [_head(x, layout) for x in (q, k, v)]
    (b, hv, t, vd) = vh.shape
    (hk, kd) = (qh.shape[1], qh.shape[-1])
    gate_type = torch.bfloat16 if _arch(q) == 3510 and g.dtype == beta.dtype == torch.bfloat16 else torch.float32
    gate = g.transpose(1, 2).to(gate_type).contiguous()
    bh = beta.transpose(1, 2).to(gate_type).contiguous()
    (gc, w, u, a) = (_empty(v, (b, hv, t), torch.float32), _empty(v, (b, hv, t, kd)), _empty(v, vh.shape), _empty(v, (b, hv, t, chunk)))
    (qhat, khat) = (_empty(qh, qh.shape if norm else (1,)), _empty(kh, kh.shape if norm else (1,)))
    (qr, kr) = [_empty(q, (b, hk, t) if norm else (1,), torch.float32) for _ in range(2)]
    # The fixed output schema requires a tensor here. A5 Prepare writes a full
    # beta_eff whenever this pointer is present, even without sigmoid.
    be = _empty(v, (b, hv, t), torch.float32)
    torch.ops.ascend_ops._chunk_gdn_prepare_direct([qh, kh, vh, gate, bh, None, None, cu, ci], [gc, w, u, a, qhat, khat, qr, kr, be], chunk, negative, exp2, norm, False, sigmoid, save)
    (qcompute, kcompute) = (qhat, khat) if norm else (qh, kh)
    h = _empty(v, (b, _chunks(cu, t, chunk), hv, kd, vd))
    vnew = _empty(v, vh.shape)
    final = _empty(v, (_seqs(cu, b), hv, kd, vd), initial.dtype if initial is not None else torch.float32) if final_requested else None
    _fwd_h(kcompute, w, u, gc, None, initial, cu, ci, h, vnew, final, chunk, exp2, svf)
    hout = h.transpose(-1, -2).contiguous() if svf and _arch(q) == 2201 else h
    out = _empty(v, (b, t, hv, vd))
    torch.ops.ascend_ops._chunk_fwd_o_direct([qcompute, kcompute, vnew, hout, gc, cu, ci], [out], scale, chunk, exp2, svf if _arch(q) != 2201 else False, 'BSND_A2_FUSED' if _arch(q) == 2201 else 'BSND')
    return (out, final, gc.transpose(1, 2).contiguous() if save else None, a if save else None, be.transpose(1, 2).contiguous() if sigmoid else None, h if states_requested else None, _model(qhat, layout) if norm and save else q if save else None, _model(khat, layout) if norm and save else k if save else None, qr if norm and save else None, kr if norm and save else None)

def _gdn_bwd(q, k, v, g, beta, a, do, initial, dht, qr, kr, beta_raw, a_log, dt_bias, cu, ci, layout, scale, chunk, exp2, gate, norm, sigmoid, svf, stream):
    import torch
    qh, kh, vh = q, k, v
    qkv_layout = "BSND" if layout == 0 else "BNSD"
    doh = do.transpose(1, 2).contiguous()
    gate_type = torch.float32 if torch.float32 in (g.dtype, beta.dtype) else torch.bfloat16
    (gh, bh) = [x.to(gate_type).transpose(1, 2).contiguous() for x in (g, beta)]
    rawh = beta_raw.to(gate_type).transpose(1, 2).contiguous() if beta_raw is not None else None
    b, hv, t, vd = (v.shape[0], v.shape[2], v.shape[1], v.shape[3]) if layout == 0 else v.shape
    head_shape = (b, hv, t, vd)
    kd = qh.shape[-1]
    (w, u, local, vn, scanned) = [_empty(v, head_shape) for _ in range(5)]
    state_shape = (b, _chunks(cu, t, chunk), hv, kd, vd)
    (h, dh) = [_empty(v, state_shape) for _ in range(2)]
    torch.ops.ascend_ops._chunk_intra_direct([qh, kh, vh, gh, bh, a, doh, cu, ci], [w, u, local], scale, chunk, exp2, qkv_layout)
    initial_kv = initial.transpose(-1, -2).contiguous() if svf and initial is not None else initial
    _fwd_h(kh, w, u, gh, None, initial_kv, cu, ci, h, vn, None, chunk, exp2, False, qkv_layout)
    del u
    dh0 = _empty(initial, initial.shape) if initial is not None else None
    _dhu(qh, kh, w, doh, local, gh, None, initial, dht, cu, ci, dh, dh0, scanned, scale, chunk, exp2, svf, qkv_layout)
    del w, local
    (dq, dk, dv) = [_empty(x, x.shape) for x in (qh, kh, vh)]
    (db, dg) = [_empty(gh, gh.shape) for _ in range(2)]
    torch.ops.ascend_ops._chunk_gdn_finalize_direct([qh, kh, vh, vn, doh, scanned, gh, bh, h, dh, a, qr, kr, rawh, cu, ci], [dq, dk, dv, db, dg], scale, chunk, norm, sigmoid, gate, False, exp2, qkv_layout)
    return (*[x.to(original.dtype) for (x, original) in zip((dq, dk, dv), (q, k, v))], db.transpose(1, 2).to(beta.dtype).contiguous(), dg.transpose(1, 2).to(g.dtype).contiguous(), dh0, None, None)

def _kda_fwd(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale, chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative, exp2, final_requested, save, states_requested, qhat_out, khat_out, qr_out, kr_out, be_out, stream):
    import torch
    packed = q.ndim == 3
    b = 1 if packed else v.shape[0]
    head_axis = (1 if layout == 2 else 0) if packed else 2 if layout == 0 else 1
    token_axis = (0 if layout == 2 else 1) if packed else 1 if layout == 0 else 2
    (hv, t, vd) = (v.shape[head_axis], v.shape[token_axis], v.shape[-1])
    (kd, hk) = (q.shape[-1], q.shape[head_axis])
    nc = _chunks(cu, t, chunk)
    v2_scenario = q.dtype == torch.bfloat16 and kd == vd == 128 and (chunk == 64) and (cu is None or all((int(y) > int(x) for (x, y) in zip(cu[:-1], cu[1:]))))
    use_v2 = v2_scenario and (epsilon != 1e-06 or norm or sigmoid or negative or (not exp2) or (hv * nc >= 4096))
    out = _empty(v, (t, hv, vd) if packed else (b, t, hv, vd))
    final = _empty(v, (_seqs(cu, b), hv, kd, vd), torch.float32) if final_requested else None
    gk = _empty(v, (b, hv, t, kd), torch.float32)
    (aqk, akk) = [_empty(v, (b, hv, t, chunk)) for _ in range(2)]
    (w, u, qg, kg, vn) = [_empty(v, (b, hv, t, kd if i in (0, 2, 3) else vd)) for i in range(5)]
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
        from ._chunk_kda import fwd_v2
        fwd_v2(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale, chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative, exp2, out, final, gk, aqk, akk, w, u, qg, kg, vn, h, qhat_out, khat_out, qr_out, kr_out, be_out, save)
    head_output = lambda x: x.squeeze(0) if packed else x
    return (out, final, head_output(gk) if not gate or save else None, head_output(aqk), head_output(akk), *[head_output(x) if save else None for x in (w, u, qg, kg, vn)], head_output(h) if save or states_requested else None, initial)
