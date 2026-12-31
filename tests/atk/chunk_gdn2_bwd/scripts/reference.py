"""CPU mathematical contract for GDN2 backward (standard WY, no alternative path).

All benchmark mathematics lives here. The chunk adjoint is checked independently
against autograd of the token recurrence. No NPU package is imported. Float64 is
the oracle dtype; float32 emulates accumulation only, not a hardware execution.
"""
from __future__ import annotations

import torch
import math


OUTPUT_NAMES = ("dq", "dk", "dv", "db", "dwg", "dg", "dh0")


def sequence_ranges(q, cu_seqlens=None):
    if q.device.type != "cpu":
        raise ValueError("reference accepts CPU tensors")
    if q.ndim == 4 and cu_seqlens is None:
        if q.shape[0] <= 0:
            raise ValueError("dense batch must be positive")
        return [(batch, 0, q.shape[1]) for batch in range(q.shape[0])]
    if q.ndim != 3 or cu_seqlens is None:
        raise ValueError("use dense BTHD or packed THD with cu_seqlens")
    if cu_seqlens.device.type != "cpu" or cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens must be a CPU integer vector")
    edges = cu_seqlens.tolist()
    if len(edges) < 2 or edges[0] != 0 or edges[-1] != q.shape[0] or any(b < a for a, b in zip(edges, edges[1:])):
        raise ValueError("invalid cumulative boundaries")
    return [(None, a, b) for a, b in zip(edges, edges[1:])]


def _view(x, spec):
    batch, start, end = spec
    return x[batch, start:end] if batch is not None else x[start:end]


def _validate(q, k, v, b, wg, g, initial_state, dht, cu_seqlens):
    ranges = sequence_ranges(q, cu_seqlens)
    if k.shape != q.shape or b.shape != q.shape or g.shape != q.shape:
        raise ValueError("q/k/b/g shapes must match")
    if v.shape[:-1] != q.shape[:-1] or wg.shape != v.shape:
        raise ValueError("v/wg must match token and equal-head dimensions")
    if q.shape[-1] <= 0 or v.shape[-1] <= 0 or q.shape[-2] <= 0:
        raise ValueError("head and channel dimensions must be positive")
    for x in (q, k, v, b, wg, g):
        if x.device.type != "cpu" or not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError("inputs must be finite CPU floating tensors")
    if (g > 0).any() or (b < 0).any() or (b > 1).any() or (wg < 0).any() or (wg > 1).any():
        raise ValueError("log decay must be nonpositive and effective gates in [0,1]")
    shape = (len(ranges), q.shape[-2], q.shape[-1], v.shape[-1])
    for state in (initial_state, dht):
        if state is not None and (state.shape != shape or state.device.type != "cpu" or not state.is_floating_point() or not torch.isfinite(state).all()):
            raise ValueError("invalid state shape/device/value")
    return ranges, shape


def recurrent_forward(q, k, v, b, wg, g, initial_state=None, *, scale=1.0, cu_seqlens=None):
    """Token recurrence, deliberately independent of triangular/WY algebra."""
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    ranges, state_shape = _validate(q, k, v, b, wg, g, initial_state, None, cu_seqlens)
    outputs, finals = [], []
    for seq, spec in enumerate(ranges):
        qq, kk, vv, bb, ww, gg = [_view(t, spec) for t in (q, k, v, b, wg, g)]
        state = q.new_zeros(state_shape[1:]) if initial_state is None else initial_state[seq]
        seq_outputs = []
        for i in range(len(qq)):
            decayed = gg[i].exp().unsqueeze(-1) * state
            residual = ww[i] * vv[i] - torch.einsum("hk,hkv->hv", bb[i] * kk[i], decayed)
            state = decayed + kk[i].unsqueeze(-1) * residual.unsqueeze(-2)
            seq_outputs.append(scale * torch.einsum("hk,hkv->hv", qq[i], state))
        outputs.append(torch.stack(seq_outputs) if seq_outputs else q.new_zeros((0, q.shape[-2], v.shape[-1])))
        finals.append(state)
    output = torch.stack(outputs) if q.ndim == 4 else torch.cat(outputs, dim=0)
    return output, torch.stack(finals)


def chunk_forward(q, k, v, b, wg, g, initial_state=None, *, scale=1.0,
                  cu_seqlens=None, chunk_size=64, saved=None):
    """Generate canonical A/Aqk and checkpoints; optional saved values are used as-is.

    saved is in (sequence, head, chunk) order. Entries contain (A, Aqk)
    or (A, Aqk, Y, R, S) from the forward at its actual storage precision.
    Tail blocks have logical shape c x c, not a second mathematical definition.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    ranges, shape = _validate(q, k, v, b, wg, g, initial_state, None, cu_seqlens)
    output = torch.zeros_like(v)
    finals, records = [], []
    for seq, spec in enumerate(ranges):
        qq, kk, vv, bb, ww, gg = [_view(t, spec) for t in (q, k, v, b, wg, g)]
        seq_final = []
        for head in range(q.shape[-2]):
            state = q.new_zeros(shape[-2:]) if initial_state is None else initial_state[seq, head]
            for start in range(0, len(qq), chunk_size):
                stop = min(start + chunk_size, len(qq))
                Q, K, V, B, W, logg = [x[start:stop, head] for x in (qq, kk, vv, bb, ww, gg)]
                c = len(Q)
                G = logg.cumsum(0)
                gamma = G.exp()
                E, Z = gamma * B * K, W * V
                # Never form K/exp(G); mask BEFORE evaluating a positive exponent.
                lower = torch.ones((c, c), dtype=torch.bool).tril()
                diff = G[:, None, :] - G[None, :, :]
                rho = torch.where(lower[..., None], diff, torch.zeros_like(diff)).exp()
                rho = torch.where(lower[..., None], rho, torch.zeros_like(rho))
                T = ((B * K)[:, None, :] * K[None, :, :] * rho).sum(-1).tril(-1)
                score = (scale * Q[:, None, :] * K[None, :, :] * rho).sum(-1).tril()
                checkpoints = ()
                if saved is None:
                    A = torch.linalg.solve_triangular(torch.eye(c, dtype=q.dtype) + T,
                                                     torch.eye(c, dtype=q.dtype), upper=False, unitriangular=True)
                    Aqk = score
                else:
                    if len(records) >= len(saved):
                        raise ValueError("insufficient saved matrices")
                    A, Aqk, *checkpoints = (x.to(q.dtype) for x in saved[len(records)])
                    if A.shape != (c, c) or Aqk.shape != (c, c):
                        raise ValueError("saved matrix shape mismatch")
                    if not torch.isfinite(A).all() or not torch.isfinite(Aqk).all():
                        raise ValueError("nonfinite saved matrix")
                    if checkpoints:
                        if len(checkpoints) != 3:
                            raise ValueError("saved checkpoints must contain Y, R, S")
                        # Evaluate the independent autograd Jacobian at the
                        # supplied forward values. d(M^-1) = -M^-1 dM M^-1.
                        A = A - A @ (T - T.detach()) @ A
                        Aqk = Aqk + (score - score.detach())
                        state = checkpoints[2] + (state - state.detach())
                Y, U = A @ E, A @ Z
                if checkpoints:
                    Y = checkpoints[0] + (Y - Y.detach())
                R = U - Y @ state
                if checkpoints:
                    R = checkpoints[1] + (R - R.detach())
                Qg = scale * gamma * Q
                delta = (G[-1] - G).exp()
                Kt = delta * K
                values = Qg @ state + Aqk @ R
                _view(output, spec)[start:stop, head] = values
                records.append(dict(seq=seq, head=head, spec=spec, start=start, stop=stop,
                                    Q=Q, K=K, V=V, B=B, W=W, G=G, gamma=gamma,
                                    E=E, Z=Z, A=A, Aqk=Aqk, Y=Y, R=R, Qg=Qg,
                                    Kt=Kt, delta=delta, S=state, rho=rho))
                state = gamma[-1, :, None] * state + Kt.T @ R
            seq_final.append(state)
        finals.append(torch.stack(seq_final))
    if saved is not None and len(records) != len(saved):
        raise ValueError("extra saved matrices")
    return output, torch.stack(finals), records


def backward(q, k, v, b, wg, g, do, initial_state=None, dht=None, *, scale=1.0,
             cu_seqlens=None, chunk_size=64, saved=None, q_rstd=None, k_rstd=None,
             accumulation_dtype=torch.float64, return_debug=False):
    """Analytic standard-WY adjoint, full tuple, no autograd dependency.

    g is STEP natural log decay. Convert other gate ABIs via helpers below.
    q/k are the saved normalized values when rstd is supplied. b is the forward
    effective gate; its derivative is the official guard's identity STE.
    Returns high-precision oracle tensors (physical output dtype is in api.md).
    """
    ranges, shape = _validate(q, k, v, b, wg, g, initial_state, dht, cu_seqlens)
    if do.shape != v.shape or do.device.type != "cpu" or not do.is_floating_point() or not torch.isfinite(do).all():
        raise ValueError("invalid dO")
    q, k, v, b, wg, g, do = [x.to(accumulation_dtype) for x in (q, k, v, b, wg, g, do)]
    initial_state = None if initial_state is None else initial_state.to(accumulation_dtype)
    dht = None if dht is None else dht.to(accumulation_dtype)
    with torch.no_grad():
        _, _, records = chunk_forward(q, k, v, b, wg, g, initial_state, scale=scale,
                                     cu_seqlens=cu_seqlens, chunk_size=chunk_size, saved=saved)
        dq, dk, dv, db, dwg, dg = [torch.zeros_like(x) for x in (q, k, v, b, wg, g)]
        dh0 = q.new_zeros(shape)
        carry = q.new_zeros(shape) if dht is None else dht.clone()
        debug = []
        for record in reversed(records):
            seq, head, spec, start, stop = [record[x] for x in ("seq", "head", "spec", "start", "stop")]
            Q,K,V,B,W,G,gamma,E,Z,A,Aqk,Y,R,Qg,Kt,delta,S,rho = [record[x] for x in
                ("Q","K","V","B","W","G","gamma","E","Z","A","Aqk","Y","R","Qg","Kt","delta","S","rho")]
            dO = _view(do, spec)[start:stop, head]
            dSnext = carry[seq, head].clone()
            X = (dO @ R.T).tril()
            Q0 = dO @ S.T
            dR = Aqk.T @ dO + Kt @ dSnext
            carry[seq, head] = Qg.T @ dO + gamma[-1, :, None] * dSnext - Y.T @ dR
            dY = -dR @ S.T
            dZ = A.T @ dR
            E0 = A.T @ dY
            dAwrite, dAerase = dR @ Z.T, dY @ E.T
            dA = dAwrite + dAerase
            J = dA @ A.T
            D = -(A.T @ J).tril(-1)
            F = R @ dSnext.T
            # Explicit causal pair reductions: no matrix-intra transformation.
            Lq, Lb, Rk = torch.zeros_like(Q), torch.zeros_like(Q), torch.zeros_like(K)
            for i in range(stop-start):
                for j in range(i+1):
                    decay = rho[i,j]
                    Lq[i] += X[i,j] * K[j] * decay
                    Rk[j] += scale * X[i,j] * Q[i] * decay
                    if j < i:
                        Lb[i] += D[i,j] * K[j] * decay
                        Rk[j] += D[i,j] * B[i] * K[i] * decay
            dQ = scale * gamma * Q0 + scale * Lq
            dK = gamma * B * E0 + delta * F + B * Lb + Rk
            dB = gamma * K * E0 + K * Lb
            dG = scale * Q * gamma * Q0 + B * K * gamma * E0 - K * delta * F
            dG += scale * Q * Lq + B * K * Lb - K * Rk
            tail = gamma[-1] * (dSnext * S).sum(-1) + (K * delta * F).sum(0)
            dG[-1] += tail
            grads = (dQ, dK, dZ * W, dB, dZ * V, dG.flip(0).cumsum(0).flip(0))
            for target, values in zip((dq,dk,dv,db,dwg,dg), grads):
                _view(target,spec)[start:stop,head] = values
            if return_debug:
                debug.append(dict(seq=seq,head=head,start=start,X=X,dR=dR,dSnext=dSnext,
                                  dY=dY,dZ=dZ,E0=E0,dAwrite=dAwrite,dAerase=dAerase,
                                  dA=dA,J=J,D=D,Lq=Lq,Lb=Lb,Rk=Rk,tail=tail,dG=dG))
        dh0.copy_(carry)
        for y,dy,rstd in ((q,dq,q_rstd),(k,dk,k_rstd)):
            if rstd is not None:
                if rstd.shape != y.shape[:-1]+(1,) or not torch.isfinite(rstd).all() or (rstd <= 0).any():
                    raise ValueError("rstd must be positive finite [...,H,1]")
                dy.copy_(rstd.to(accumulation_dtype) * (dy - y * (y*dy).sum(-1,keepdim=True)))
        result=(dq,dk,dv,db,dwg,dg,dh0)
        return (result,list(reversed(debug))) if return_debug else result


def decay_from_raw(raw, a_log, dt_bias=None, *, lower_bound=None):
    """Official two decay modes; parameters broadcast as [H,1] and [H,DK]."""
    x = raw if dt_bias is None else raw + dt_bias
    a = a_log.exp()
    if lower_bound is None:
        return -a * torch.nn.functional.softplus(x)
    if lower_bound >= 0:
        raise ValueError("lower_bound must be negative")
    return lower_bound * torch.sigmoid(a*x)


def decay_vjp(raw, a_log, dt_bias, dlogg, *, lower_bound=None):
    x = raw if dt_bias is None else raw + dt_bias
    a = a_log.exp()
    if lower_bound is None:
        dx = -a * torch.sigmoid(x) * dlogg
        da_terms = -a * torch.nn.functional.softplus(x) * dlogg
    else:
        sig = torch.sigmoid(a*x)
        dx = lower_bound*a*sig*(1-sig)*dlogg
        da_terms = dx*x
    token_dims = tuple(range(raw.ndim-2))
    da = da_terms.sum(dim=(*token_dims,raw.ndim-1)).reshape_as(a_log)
    dbias = None if dt_bias is None else dx.sum(dim=token_dims)
    return dx, da, dbias


def step_from_prefix(prefix, *, cu_seqlens=None, chunk_size=64):
    """Decode a saved chunk-prefix cache; returned dg still means STEP gradient."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    result = torch.empty_like(prefix)
    for spec in sequence_ranges(prefix, cu_seqlens):
        source, target = _view(prefix, spec), _view(result, spec)
        for start in range(0, len(source), chunk_size):
            stop = min(start + chunk_size, len(source))
            target[start] = source[start]
            target[start+1:stop] = source[start+1:stop] - source[start:stop-1]
    return result


def gdn2_backward(q, k, v, b, wg, g, do, initial_state=None, dht=None, *,
                  saved, scale=1.0, cu_seqlens=None, chunk_size=64,
                  gate_input_mode="step", a_log=None, dt_bias=None, lower_bound=None,
                  q_rstd=None, k_rstd=None, accumulation_dtype=torch.float64):
    """Frozen nine-position CPU interface; absent parameter grads are None.

    saved contains forward A/Aqk values, used as-is. PREFIX is a cache encoding,
    not an independent prefix-valued differentiable input. RAW returns d(raw).
    The core math accepts small channel sizes for independent proof tests;
    the first device tiling is C=64, DK=DV=128 (see docs/api.md).
    """
    if saved is None:
        raise ValueError("public reference requires saved forward matrices")
    if gate_input_mode == "step":
        logg = g
    elif gate_input_mode == "prefix":
        logg = step_from_prefix(g, cu_seqlens=cu_seqlens, chunk_size=chunk_size)
    elif gate_input_mode == "raw":
        if a_log is None or a_log.shape != (q.shape[-2], 1):
            raise ValueError("RAW needs A_log[H,1]")
        if dt_bias is not None and dt_bias.shape != (q.shape[-2], q.shape[-1]):
            raise ValueError("dt_bias shape must be [H,DK]")
        logg = decay_from_raw(g.to(accumulation_dtype), a_log.to(accumulation_dtype),
                             None if dt_bias is None else dt_bias.to(accumulation_dtype),
                             lower_bound=lower_bound)
    else:
        raise ValueError("gate_input_mode must be step, prefix or raw")
    core = backward(q, k, v, b, wg, logg, do, initial_state, dht,
                    scale=scale, cu_seqlens=cu_seqlens, chunk_size=chunk_size,
                    saved=saved, q_rstd=q_rstd, k_rstd=k_rstd,
                    accumulation_dtype=accumulation_dtype)
    da = dbias = None
    if gate_input_mode == "raw":
        draw, da, dbias = decay_vjp(g.to(accumulation_dtype), a_log.to(accumulation_dtype),
                                   None if dt_bias is None else dt_bias.to(accumulation_dtype),
                                   core[5], lower_bound=lower_bound)
        core = (*core[:5], draw, core[6])
    return (*core, da, dbias)
