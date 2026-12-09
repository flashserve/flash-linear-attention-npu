"""Scheduling for the existing three-stage KDA forward/backward paths."""
from ._direct_runtime import runtime
from ._direct_ops import _chunks, _dhu, _empty, _fwd_h, _head


def fwd_v2(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale,
           chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative,
           exp2, out, final, gk, aqk, akk, w, u, qg, kg, vn, h,
           qhat_out, khat_out, qr_out, kr_out, be_out, save):
    import torch
    rt = runtime()
    packed = q.ndim == 3
    b, hv, t, kd = gk.shape
    hk = q.shape[1 if layout in (0, 2) else 0] if packed else q.shape[2 if layout == 0 else 1]
    squeeze = lambda x: x.squeeze(0) if packed else x
    qgs = _empty(v, w.shape)
    mode = 2 if save or any(x is not None for x in (qhat_out, khat_out, qr_out, kr_out, be_out)) else 3
    qhat = qhat_out if qhat_out is not None else _empty(q, (hk, t, kd) if packed else (b, hk, t, kd))
    khat = khat_out if khat_out is not None else _empty(q, qhat.shape)
    qr = qr_out if qr_out is not None else _empty(q, (hk, t) if packed else (b, hk, t), torch.float32)
    kr = kr_out if kr_out is not None else _empty(q, qr.shape, torch.float32)
    be = be_out if be_out is not None else _empty(v, (hv, t) if packed else (b, hv, t), torch.float32)
    placeholder = lambda dtype: _empty(q, (1,), dtype)
    outputs = [squeeze(gk), squeeze(aqk), squeeze(akk), squeeze(w), squeeze(u),
               squeeze(qg) if mode == 2 else placeholder(q.dtype), squeeze(kg), squeeze(qgs),
               qhat if mode == 2 else placeholder(q.dtype), khat if mode == 2 else placeholder(q.dtype),
               qr if mode == 2 else placeholder(torch.float32), kr if mode == 2 else placeholder(torch.float32),
               be if mode == 2 else placeholder(torch.float32)]
    rt.launch("kda_fwd_prepare_arch22" if rt.arch == 2201 else "kda_fwd_prepare_arch35",
        "ChunkKdaFwdPrepare", [q, k, v, g, beta, alog, bias, cu, ci], outputs,
        [("layout", ("BSND", "BNSD", "TND", "NTD")[layout]), ("scale", float(scale)),
         ("chunk_size", chunk), ("epsilon", epsilon), ("use_qk_l2norm_in_kernel", norm),
         ("use_gate_in_kernel", gate), ("use_beta_sigmoid_in_kernel", sigmoid),
         ("allow_neg_eigval", negative), ("safe_gate", safe), ("lower_bound", lower),
         ("use_exp2", exp2), ("output_mode", mode)],
        beta="bf16" if rt.arch == 2201 and beta.dtype == torch.bfloat16 else "fp32",
        raw_g="bf16" if rt.arch == 2201 and g.dtype == torch.bfloat16 else "fp32")
    _fwd_h(kg, w, u, None, gk, initial, cu, ci, h, vn, final, chunk, exp2, svf)
    rt.launch("kda_fwd_finalize", "ChunkKdaFwdFinalize",
        [squeeze(qgs), squeeze(aqk), vn, h, cu, ci], [out],
        [("output_layout", "TND" if packed else "BSND"), ("state_v_first", svf)])


def bwd(q, k, v, beta, gk, aqk, akk, w, qg, kg, vn, h, do, raw, alog,
        bias, cu, ci, scale, chunk, safe, gate, lower, save, exp2, svf,
        optimized, qr, kr, be, layout, sigmoid, negative, stream):
    import torch
    rt = runtime()
    packed = q.ndim == 3
    qh, kh = [_head(x, (3 if packed else 1) if qr is not None else layout) for x in (q, k)]
    vh = _head(v, layout)
    b, hv, t, vd = vh.shape
    kd = qh.shape[-1]
    # These are the same head-major intermediates as the original total L2.
    bh = be if sigmoid else (beta.transpose(0, 1) if packed else beta.transpose(1, 2)).contiguous()
    bias_used = bias.reshape(hv, kd) if bias is not None else torch.zeros((hv, kd), dtype=torch.float32, device=q.device)
    with_batch = lambda x: x.unsqueeze(0) if packed and x is not None else x
    state = (b, _chunks(cu, t, chunk), hv, kd, vd)
    if not save:
        w, u, qg, kg = [_empty(v, vh.shape) for _ in range(4)]
        gk = _empty(v, vh.shape, torch.float32)
        vn, h = _empty(v, vh.shape), _empty(v, state)
        rt.launch("kda_bwd_recompute", "ChunkKdaBwdRecompute",
            [q.unsqueeze(0) if packed else q, k.unsqueeze(0) if packed else k,
             v.unsqueeze(0) if packed else v, raw.unsqueeze(0) if packed else raw,
             with_batch(bh), with_batch(akk), alog, bias_used, cu, ci],
            [w, u, qg, kg, gk], [("chunk_size", chunk), ("use_gate_in_kernel", gate),
             ("use_exp2", exp2), ("lower_bound", lower),
             ("input_layout", "NTD" if packed else "BNSD"),
             ("model_layout", ("BSND", "BNSD", "TND", "NTD")[layout]),
             ("qk_head_major", qr is not None)])
        _fwd_h(kg, w, u, None, gk, None, cu, ci, h, vn, None, chunk, exp2, svf)
    else:
        w, qg, kg, vn, gk = [with_batch(x) for x in (w, qg, kg, vn, gk)]
        h = h.unsqueeze(0) if packed else h
    do_head = (do.transpose(0, 1).unsqueeze(0) if packed else do.transpose(1, 2)).contiguous()
    da = _empty(v, with_batch(aqk).shape, torch.float32)
    local, dqraw = _empty(v, vh.shape), _empty(v, vh.shape, torch.float32)
    raw_layout = "NTD" if packed else "BNSD"
    rt.launch("kda_bwd_prepare", "ChunkKdaBwdPrepare",
        [aqk, vn.squeeze(0) if packed else vn, do_head.squeeze(0) if packed else do_head,
         h.squeeze(0) if packed else h, cu, ci],
        [da.squeeze(0) if packed else da, local.squeeze(0) if packed else local,
         dqraw.squeeze(0) if packed else dqraw],
        [("scale", float(scale)), ("chunk_size", chunk), ("state_v_first", svf), ("layout", raw_layout)])
    dh, scanned = _empty(v, state), _empty(v, vh.shape)
    _dhu(qg, kg, w, do_head, local, None, gk, None, None, cu, ci,
         dh, None, scanned, scale, chunk, exp2, False)
    dq, dk, dv = [_empty(x, x.shape) for x in (q, k, v)]
    db = _empty(beta, beta.shape, bh.dtype)
    dg = _empty(raw, raw.shape)
    dalog, dbias = _empty(q, (hv,), torch.float32), _empty(q, (hv, kd), torch.float32)
    # The public Finalize owns the layout-aware gate gradient and
    # deterministic parameter reduction. Its existing kernel body is reused.
    rt.launch("kda_bwd_finalize_arch22" if rt.arch == 2201 else "kda_bwd_finalize_arch35", "ChunkKdaBwdFinalize",
        [q, k, v, gk.squeeze(0) if packed else gk, raw, bh, alog, bias_used,
         akk, vn.squeeze(0) if packed else vn, h.squeeze(0) if packed else h,
         dh.squeeze(0) if packed else dh, scanned.squeeze(0) if packed else scanned,
         da.squeeze(0) if packed else da, dqraw.squeeze(0) if packed else dqraw, qr, kr, cu, ci],
        [dq, dk, dv, db, dg, dalog, dbias], [("scale", ("double", scale)),
         ("lower_bound", ("double", lower)), ("chunk_size", chunk), ("safe_gate", safe),
         ("use_gate_in_kernel", gate), ("use_exp2", exp2), ("state_v_first", svf),
         ("use_beta_sigmoid_in_kernel", sigmoid), ("allow_neg_eigval", negative),
         ("output_layout", ("BSND", "BNSD", "TND", "NTD")[layout]),
         ("model_layout", ("BSND", "BNSD", "TND", "NTD")[layout])],
        beta="bf16" if bh.dtype == torch.bfloat16 else "fp32",
        raw_g="bf16" if raw.dtype == torch.bfloat16 else "fp32")
    return dq, dk, dv, db.to(beta.dtype), dg, None, dalog, dbias if bias is not None else None
