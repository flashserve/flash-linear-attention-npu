"""Direct implementations of the existing boxed KDA/GDN call shapes.

This module only arranges tensors and schedules existing production kernels.
Support decisions and TilingKeys come from their Host tilers.
"""
from ._direct_runtime import runtime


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
    return sum((int(b) - int(a) + chunk - 1) // chunk for a, b in zip(cu[:-1], cu[1:])) \
        if cu is not None else (tokens + chunk - 1) // chunk


def _seqs(cu, batch):
    return len(cu) - 1 if cu is not None else batch


def _fwd_h(k, w, u, g, gk, initial, cu, ci, h, vnew, final,
           chunk, exp2, svf):
    import torch
    b, hk, t, kd = k.shape
    hv, vd = u.shape[1], u.shape[-1]
    counts = [(int(y) - int(x) + chunk - 1) // chunk for x, y in zip(cu[:-1], cu[1:])] \
        if cu is not None else []
    inputs = [k, w, u, g, gk, initial, cu, ci]
    runtime().launch("fwd_h", "ChunkFwdH", inputs,
        [h, vnew] + ([final] if final is not None else []), [("output_final_state", final is not None),
        ("chunk_size", chunk), ("save_new_value", True), ("use_exp2", exp2),
        ("state_v_first", svf), ("logical_batch", b), ("logical_seqlen", t),
        ("logical_k_heads", hk), ("logical_v_heads", hv), ("logical_k_dim", kd),
        ("logical_v_dim", vd), ("seq_chunk_counts", counts), ("layout", "BNSD")],
        values=inputs + [h, vnew, final])


def _dhu(q, k, w, do, dv, g, gk, initial, dht, cu, ci,
         dh, dh0, dv2, scale, chunk, exp2, svf):
    dh0_arg = dh0 if dh0 is not None else _empty(q, (_seqs(cu, q.shape[0]), w.shape[1], q.shape[-1], dv.shape[-1]))
    runtime().launch("bwd_dhu", "ChunkGatedDeltaRuleBwdDhu",
        [q, k, w, do, dv, g, gk, initial, dht, cu, ci], [dh, dh0_arg, dv2],
        [("scale", ("double", scale)), ("chunk_size", chunk),
         ("use_exp2", exp2), ("state_v_first", svf), ("layout", "BNSD")])


def gdn_fwd(q, k, v, g, beta, initial, cu, ci, layout, scale, chunk, exp2,
            norm, sigmoid, negative, save, final_requested, states_requested,
            svf, stream):
    import torch
    qh, kh, vh = [_head(x, layout) for x in (q, k, v)]
    b, hv, t, vd = vh.shape
    hk, kd = qh.shape[1], qh.shape[-1]
    rt = runtime()
    gate_type = torch.bfloat16 if rt.arch == 3510 and g.dtype == beta.dtype == torch.bfloat16 else torch.float32
    gate = g.transpose(1, 2).to(gate_type).contiguous()
    bh = beta.transpose(1, 2).to(gate_type).contiguous()
    gc, w, u, a = (_empty(v, (b, hv, t), torch.float32),
        _empty(v, (b, hv, t, kd)), _empty(v, vh.shape), _empty(v, (b, hv, t, chunk)))
    qhat, khat = _empty(qh, qh.shape), _empty(kh, kh.shape)
    qr, kr = [_empty(q, (b, hk, t), torch.float32) for _ in range(2)]
    be = _empty(v, (b, hv, t), torch.float32)
    prepare = "gdn_prepare_arch22" if rt.arch == 2201 else "gdn_prepare_arch35"
    rt.launch(prepare, "ChunkGatedDeltaRuleFwdPrepare",
        [qh, kh, vh, gate, bh, None, None, cu, ci],
        [gc, w, u, a, qhat, khat, qr, kr, be],
        [("chunk_size", chunk), ("allow_neg_eigval", negative), ("use_exp2", exp2),
         ("use_qk_l2norm", norm), ("use_gate_in_kernel", False),
         ("use_beta_sigmoid", sigmoid), ("output_a", save)],
        beta="bf16" if gate_type == torch.bfloat16 else "fp32")
    qcompute, kcompute = (qhat, khat) if norm else (qh, kh)
    h = _empty(v, (b, _chunks(cu, t, chunk), hv, kd, vd))
    vnew = _empty(v, vh.shape)
    final = _empty(v, (_seqs(cu, b), hv, kd, vd),
        initial.dtype if initial is not None else torch.float32) if final_requested else None
    _fwd_h(kcompute, w, u, gc, None, initial, cu, ci, h, vnew, final, chunk, exp2, svf)
    # The public output is always token-major. A2 FwdO uses K-first state.
    hout = h.transpose(-1, -2).contiguous() if svf and rt.arch == 2201 else h
    out = _empty(v, (b, t, hv, vd))
    rt.launch("fwd_o", "ChunkFwdO", [qcompute, kcompute, vnew, hout, gc, cu, ci], [out],
        [("scale", ("double", scale)), ("chunk_size", chunk), ("use_exp2", exp2),
         ("state_v_first", svf if rt.arch != 2201 else False),
         ("output_layout", "BSND_A2_FUSED" if rt.arch == 2201 else "BSND")])
    return (out, final, gc.transpose(1, 2).contiguous() if save else None,
            a if save else None, be.transpose(1, 2).contiguous() if sigmoid else None,
            h if states_requested else None,
            _model(qhat, layout) if norm and save else q if save else None,
            _model(khat, layout) if norm and save else k if save else None,
            qr if norm and save else None, kr if norm and save else None)


def gdn_bwd(q, k, v, g, beta, a, do, initial, dht, qr, kr, beta_raw,
            a_log, dt_bias, cu, ci, layout, scale, chunk, exp2, gate,
            norm, sigmoid, svf, stream):
    import torch
    qh, kh, vh = [_head(x, layout) for x in (q, k, v)]
    doh = do.transpose(1, 2).contiguous()
    gate_type = torch.float32 if torch.float32 in (g.dtype, beta.dtype) else torch.bfloat16
    gh, bh = [x.to(gate_type).transpose(1, 2).contiguous() for x in (g, beta)]
    rawh = beta_raw.to(gate_type).transpose(1, 2).contiguous() if beta_raw is not None else None
    b, hv, t, vd = vh.shape
    kd = qh.shape[-1]
    w, u, local, vn, scanned = [_empty(v, vh.shape) for _ in range(5)]
    state_shape = (b, _chunks(cu, t, chunk), hv, kd, vd)
    h, dh = [_empty(v, state_shape) for _ in range(2)]
    rt = runtime()
    rt.launch("gdn_bwd_intra", "ChunkGdnBwdIntra", [qh, kh, vh, gh, bh, a, doh, cu, ci],
        [w, u, local], [("scale", ("double", scale)), ("chunk_size", chunk),
         ("use_exp2", exp2), ("layout", "BNSD")])
    initial_kv = initial.transpose(-1, -2).contiguous() if svf and initial is not None else initial
    _fwd_h(kh, w, u, gh, None, initial_kv, cu, ci, h, vn, None, chunk, exp2, False)
    del u
    dh0 = _empty(initial, initial.shape) if initial is not None else None
    _dhu(qh, kh, w, doh, local, gh, None, initial, dht, cu, ci,
         dh, dh0, scanned, scale, chunk, exp2, svf)
    del w, local
    # Finalize writes QKV gradients in QKV dtype and scalar gradients in the
    # common gate dtype, exactly as the existing L2's temporary output tensors.
    dq, dk, dv = [_empty(x, x.shape) for x in (qh, kh, vh)]
    db, dg = [_empty(gh, gh.shape) for _ in range(2)]
    rt.launch("gdn_bwd_finalize_arch22" if rt.arch == 2201 else "gdn_bwd_finalize_arch35",
        "ChunkGatedDeltaRuleBwdFinalize",
        [qh, kh, vh, vn, doh, scanned, gh, bh, h, dh, a, qr, kr, rawh, cu, ci],
        [dq, dk, dv, db, dg], [("scale", ("double", scale)), ("chunk_size", chunk),
         ("use_qk_l2norm_in_kernel", norm), ("use_beta_sigmoid_in_kernel", sigmoid),
         ("use_gate_in_kernel", gate), ("state_v_first", False),
         ("use_exp2", exp2), ("layout", "BNSD")])
    return (*[_model(x.to(original.dtype), layout) for x, original in zip((dq, dk, dv), (q, k, v))],
        db.transpose(1, 2).to(beta.dtype).contiguous(),
        dg.transpose(1, 2).to(g.dtype).contiguous(), dh0, None, None)


def kda_fwd(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale,
            chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative,
            exp2, final_requested, save, states_requested,
            qhat_out, khat_out, qr_out, kr_out, be_out, stream):
    import torch
    # The original Stable adapter selects V2 for feature switches or >=4096
    # value-head/chunk work items. Keep that route when changing launch syntax.
    packed = q.ndim == 3
    # Derive dimensions without materializing unused head-major copies. V2
    # Prepare consumes the original layout; dense V1 does so too.
    b = 1 if packed else v.shape[0]
    head_axis = (1 if layout == 2 else 0) if packed else (2 if layout == 0 else 1)
    token_axis = (0 if layout == 2 else 1) if packed else (1 if layout == 0 else 2)
    hv, t, vd = v.shape[head_axis], v.shape[token_axis], v.shape[-1]
    kd, hk = q.shape[-1], q.shape[head_axis]
    nc = _chunks(cu, t, chunk)
    v2_scenario = (q.dtype == torch.bfloat16 and kd == vd == 128 and chunk == 64
                   and (cu is None or all(int(y) > int(x) for x, y in zip(cu[:-1], cu[1:]))))
    use_v2 = v2_scenario and (epsilon != 1e-6 or norm or sigmoid or negative or not exp2 or hv * nc >= 4096)
    out = _empty(v, (t, hv, vd) if packed else (b, t, hv, vd))
    final = _empty(v, (_seqs(cu, b), hv, kd, vd), torch.float32) if final_requested else None
    gk = _empty(v, (b, hv, t, kd), torch.float32)
    aqk, akk = [_empty(v, (b, hv, t, chunk)) for _ in range(2)]
    w, u, qg, kg, vn = [_empty(v, (b, hv, t, kd if i in (0, 2, 3) else vd)) for i in range(5)]
    h = _empty(v, (b, nc, hv, kd, vd))
    rt = runtime()
    if not use_v2:
        # L2 preserves dense BSND/BNSD inputs. Only packed TND is transposed
        # to NTD and expanded to B=1. Preserve that choice: converting dense
        # BSND to BNSD can select a different matmul accumulation path.
        bh = ((beta.transpose(0, 1) if layout == 2 else beta).unsqueeze(0) if packed
              else beta.transpose(1, 2) if layout == 0 else beta).contiguous()
        fused_inputs = [_head(x, layout) for x in (q, k, v, g)] if packed else [q, k, v, g]
        state_in = initial.transpose(-1, -2).contiguous() if svf and initial is not None else initial
        split = rt.arch == 3510 and nc > 1 and (cu is not None or t % chunk)
        state_out = _empty(v, (_seqs(cu, b), hv, kd, vd) if final_requested or split else (1,), torch.float32)
        qgs, seed = [_empty(v, (b, hv, t, vd) if split else (1,)) for _ in range(2)]
        if not save and not split:
            w, u, qg, kg, vn = [_empty(v, (1,)) for _ in range(5)]
            if gate:
                gk = _empty(v, (1,), torch.float32)
            if not states_requested:
                h = _empty(v, (1,))
        outputs = [out.unsqueeze(0) if packed else out, state_out, gk, aqk, akk, w, u, qg, kg, vn, h, qgs, seed]
        stages = range(4) if split else (-1,)
        for stage in stages:
            rt.launch("kda_fwd", "ChunkKdaFwd",
                [*fused_inputs, bh, alog, bias, state_in, cu, ci], outputs,
                [("layout", "BSND" if not packed and layout == 0 else "BNSD"),
                 ("scale", ("double", scale)), ("chunk_size", chunk),
                 ("safe_gate", safe), ("lower_bound", lower), ("use_gate_in_kernel", gate),
                 ("state_v_first", False), ("stage", stage)],
                beta="bf16" if beta.dtype == torch.bfloat16 else "fp32")
        if final is not None:
            final.copy_(state_out.transpose(-1, -2) if svf else state_out)
        if svf and (save or states_requested):
            h = h.transpose(-1, -2).contiguous()
    else:
        from ._direct_kda import fwd_v2
        fwd_v2(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale, chunk,
            safe, lower, gate, svf, epsilon, norm, sigmoid, negative, exp2,
            out, final, gk, aqk, akk, w, u, qg, kg, vn, h,
            qhat_out, khat_out, qr_out, kr_out, be_out, save)
    head_output = lambda x: x.squeeze(0) if packed else x
    return (out, final, head_output(gk) if not gate or save else None,
        head_output(aqk), head_output(akk),
        *[head_output(x) if save else None for x in (w, u, qg, kg, vn)],
        head_output(h) if save or states_requested else None)


OPS = {"npu_chunk_gated_delta_rule_fwd": gdn_fwd,
       "npu_chunk_gated_delta_rule_bwd": gdn_bwd,
       "npu_chunk_kda_fwd": kda_fwd}
