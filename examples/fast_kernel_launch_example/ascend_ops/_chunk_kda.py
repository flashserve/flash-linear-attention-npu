# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Host scheduling for the existing KDA composition."""
import torch
from .chunk_kda_gdn import _arch, _chunks, _dhu, _empty, _fwd_h


def fwd_v2(q, k, v, g, beta, alog, bias, initial, cu, ci, layout, scale, chunk, safe, lower, gate, svf, epsilon, norm, sigmoid, negative, exp2, out, final, gk, aqk, akk, w, u, qg, kg, vn, h, qhat_out, khat_out, qr_out, kr_out, be_out, save):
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

def bwd(q, k, v, beta, gk, aqk, akk, w, qg, kg, vn, h, do, raw, alog, bias, cu, ci, scale, chunk, safe, gate, lower, save, exp2, svf, optimized, qr, kr, be, layout, sigmoid, negative, stream):
    import torch
    packed = q.ndim == 3
    b = 1 if packed else v.shape[0]
    head_axis = (1 if layout == 2 else 0) if packed else (2 if layout == 0 else 1)
    token_axis = (0 if layout == 2 else 1) if packed else (1 if layout == 0 else 2)
    hv, t, vd = v.shape[head_axis], v.shape[token_axis], v.shape[-1]
    kd = q.shape[-1]
    head_shape = (b, hv, t, vd)
    bh = be if sigmoid else (beta.transpose(0, 1) if packed else beta.transpose(1, 2)).contiguous()
    bias_used = bias.reshape(hv, kd) if bias is not None else torch.zeros((hv, kd), dtype=torch.float32, device=q.device)
    with_batch = lambda x: x.unsqueeze(0) if packed and x is not None else x
    state = (b, _chunks(cu, t, chunk), hv, kd, vd)
    if not save:
        raise NotImplementedError("direct KDA backward requires disable_recompute=True")
    else:
        (w, qg, kg, vn, gk) = [with_batch(x) for x in (w, qg, kg, vn, gk)]
        h = h.unsqueeze(0) if packed else h
    do_head = (do.transpose(0, 1).unsqueeze(0) if packed else do.transpose(1, 2)).contiguous()
    da = _empty(v, with_batch(aqk).shape, torch.float32)
    (local, dqraw) = (_empty(v, head_shape), _empty(v, head_shape, torch.float32))
    raw_layout = 'NTD' if packed else 'BNSD'
    torch.ops.ascend_ops._chunk_kda_bwd_prepare_direct([aqk, vn.squeeze(0) if packed else vn, do_head.squeeze(0) if packed else do_head, h.squeeze(0) if packed else h, cu, ci], [da.squeeze(0) if packed else da, local.squeeze(0) if packed else local, dqraw.squeeze(0) if packed else dqraw], float(scale), chunk, svf, raw_layout)
    (dh, scanned) = (_empty(v, state), _empty(v, head_shape))
    _dhu(qg, kg, w, do_head, local, None, gk, None, None, cu, ci, dh, None, scanned, scale, chunk, exp2, False)
    (dq, dk, dv) = [_empty(x, x.shape) for x in (q, k, v)]
    db = _empty(beta, beta.shape, bh.dtype)
    dg = _empty(raw, raw.shape)
    (dalog, dbias) = (_empty(q, (hv,), torch.float32), _empty(q, (hv, kd), torch.float32))
    torch.ops.ascend_ops._chunk_kda_bwd_finalize_direct([q, k, v, gk.squeeze(0) if packed else gk, raw, bh, alog, bias_used, akk, vn.squeeze(0) if packed else vn, h.squeeze(0) if packed else h, dh.squeeze(0) if packed else dh, scanned.squeeze(0) if packed else scanned, da.squeeze(0) if packed else da, dqraw.squeeze(0) if packed else dqraw, qr, kr, cu, ci], [dq, dk, dv, db, dg, dalog, dbias], scale, lower, chunk, safe, gate, exp2, svf, sigmoid, negative, ('BSND', 'BNSD', 'TND', 'NTD')[layout], ('BSND', 'BNSD', 'TND', 'NTD')[layout])
    return (dq, dk, dv, db.to(beta.dtype), dg, None, dalog,
            dbias.reshape(bias.shape) if bias is not None else None)
