"""Independent CPU KDA oracle; no fla_npu or NPU dependencies.

Semantics: PR #866 at f9cc41fa, recurrent_reference, with explicit FP64 math.
This mathematical oracle is not a bitwise model of chunk BF16 rounding.
"""
from __future__ import annotations

from typing import NamedTuple

import torch


def reference(q, k, v, g, beta, *, A_log=None, dt_bias=None, scale=None,
              initial_state=None, epsilon=1e-6, lower_bound=-5.0, use_gate_in_kernel=True,
              use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, chunk_starts=()):
    """Return BSND output and FP64 final state; preserve CPU autograd."""
    if any(t is not None and t.device.type != "cpu" for t in (q, k, v, g, beta, A_log, dt_bias)):
        raise ValueError("reference accepts CPU tensors only")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape != g.shape:
        raise ValueError("q/k/v/g must have equal BNSD shapes")
    b, h, tokens, dim = q.shape
    if b != 1 or dim != 128 or tokens < 1 or h < 1 or beta.shape != q.shape[:-1]:
        raise ValueError("expected B=1, H,T>0, K=V=128 and BNS beta")
    if A_log is not None and A_log.shape != (h,):
        raise ValueError("A_log must be [H]")
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + epsilon)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + epsilon)
    gate = g
    if use_gate_in_kernel:
        bias = 0 if dt_bias is None else dt_bias.double().reshape(1, h, 1, dim)
        alpha = 1 if A_log is None else A_log.double().exp()[None, :, None, None]
        gate = (-alpha * torch.nn.functional.softplus(g + bias) if lower_bound is None else
                lower_bound * torch.sigmoid(alpha * (g + bias)))
    if use_beta_sigmoid_in_kernel:
        beta = beta.sigmoid()
    state = (q.new_zeros((b, h, dim, dim)) if initial_state is None
             else initial_state.double())
    if state.shape != (b, h, dim, dim):
        raise ValueError("invalid initial_state shape")
    scale = dim ** -0.5 if scale is None else scale
    outputs, states = [], []
    requested = set(chunk_starts)
    for t in range(tokens):
        if t in requested:
            states.append(state)
        decayed = state * gate[:, :, t].exp().unsqueeze(-1)
        key = k[:, :, t]
        error = (v[:, :, t] - (key.unsqueeze(-1) * decayed).sum(-2)) * beta[:, :, t, None]
        state = decayed + key.unsqueeze(-1) * error.unsqueeze(-2)
        outputs.append((q[:, :, t, :, None] * state).sum(-2) * scale)
    output = torch.stack(outputs, dim=1)
    return (output, state, torch.cat(states, dim=0)) if requested else (output, state)


def merge_reference(summaries, rank):
    """Exclusive ordered prefix of CPU [P,H,K,V+K] FP32 summaries."""
    if summaries.device.type != "cpu" or summaries.ndim != 4:
        raise ValueError("expected CPU [P,H,K,V+K] summaries")
    p, h, k, width = summaries.shape
    if k != 128 or width != 256 or not 0 <= rank < p:
        raise ValueError("invalid summary shape or rank")
    state = summaries.new_zeros((h, k, 128), dtype=torch.float64)
    for source in range(rank):
        e = summaries[source, ..., :128].double()
        m = summaries[source, ..., 128:].double()
        state = m @ state + e
    return state


class Chunk32Factors(NamedTuple):
    aqk: torch.Tensor
    akk: torch.Tensor
    w: torch.Tensor
    u: torch.Tensor
    qg: torch.Tensor
    kg: torch.Tensor
    decay: torch.Tensor


def _chunk32_normalization(q, k, g, beta, a_log, dt_bias):
    q, k, g, beta = (tensor.double() for tensor in (q, k, g, beta))
    q_rstd = torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k_rstd = torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    biased_gate = g if dt_bias is None else g + dt_bias.double().reshape(1, k.shape[1], 1, k.shape[-1])
    gate_scale = a_log.double().exp()[None, :, None, None]
    gate_sigmoid = (gate_scale * biased_gate).sigmoid()
    return q * q_rstd, k * k_rstd, q_rstd, k_rstd, biased_gate, gate_scale, gate_sigmoid, beta.sigmoid().unsqueeze(-1)


def _chunk32_decay_between_tokens(cumulative):
    rows = cumulative.shape[-2]
    causal = torch.ones((rows, rows), dtype=torch.bool).tril()
    differences = cumulative.unsqueeze(-2) - cumulative.unsqueeze(-3)
    return differences.masked_fill(~causal[..., None], 0).exp()


def chunk32_factors(q, k, v, g, beta, *, A_log, dt_bias=None, scale=None, lower_bound=-5.0):
    """Form the BT32 cache matrices in FP64 before device rounding and padding."""
    raw = (q, k, v, g, beta, A_log) + (() if dt_bias is None else (dt_bias,))
    if any(t.device.type != "cpu" for t in raw) or not 1 <= q.shape[2] <= 32:
        raise ValueError("expected one CPU chunk with 1 through 32 valid tokens")
    q, k, _, _, _, _, gate_sigmoid, beta = _chunk32_normalization(q, k, g, beta, A_log, dt_bias)
    v = v.double()
    cumulative = (lower_bound * gate_sigmoid).cumsum(dim=-2)
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    rows = q.shape[-2]
    eye = torch.eye(rows, dtype=torch.float64)
    decay_between_tokens = _chunk32_decay_between_tokens(cumulative)
    decay_keys = k.unsqueeze(-3) * decay_between_tokens
    aqk = ((q.unsqueeze(-2) * decay_keys).sum(dim=-1) * scale).tril()
    triangular = eye + (beta * (k.unsqueeze(-2) * decay_keys).sum(dim=-1)).tril(-1)
    akk = torch.linalg.solve_triangular(triangular, eye, upper=False, unitriangular=True)
    growth = cumulative.exp()
    last_gate = cumulative[..., -1:, :]
    return Chunk32Factors(aqk, akk, akk @ (beta * k * growth), akk @ (beta * v),
                          q * growth * scale, k * (last_gate - cumulative).exp(),
                          last_gate.squeeze(-2).exp())


def chunk32_boundary_grad(factors, dout, dstate):
    """Propagate a chunk's K-first state gradient from its exit to its entry."""
    corrected_grad = factors.aqk.transpose(-1, -2) @ dout + factors.kg @ dstate
    return (factors.qg.transpose(-1, -2) @ dout + factors.decay.unsqueeze(-1) * dstate
            - factors.w.transpose(-1, -2) @ corrected_grad)


def chunk32_boundary_summary(factors, dout):
    """Return the additive and linear parts of the same reverse state map."""
    w_transpose = factors.w.transpose(-1, -2)
    dz = factors.aqk.transpose(-1, -2) @ dout
    return (factors.qg.transpose(-1, -2) @ dout - w_transpose @ dz,
            torch.diag_embed(factors.decay) - w_transpose @ factors.kg)


def chunk32_backward(q, k, v, g, beta, *, A_log, dt_bias=None, scale=None, lower_bound=-5.0,
                     factors, state, dout, dstate):
    """FP64 BT32 gradient from the saved factors and the two adjoint inputs."""
    q, k, q_rstd, k_rstd, biased_gate, gate_scale, gate_sigmoid, beta = _chunk32_normalization(
        q, k, g, beta, A_log, dt_bias,
    )
    v = v.double()
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    cumulative = (lower_bound * gate_sigmoid).cumsum(dim=-2)
    from_start = cumulative.exp()
    to_end = (cumulative[..., -1:, :] - cumulative).exp()
    between = _chunk32_decay_between_tokens(cumulative)
    key_from_start = k * from_start

    corrected = factors.u - factors.w @ state
    dcorrected = factors.aqk.transpose(-1, -2) @ dout + factors.kg @ dstate
    dstate_in = (factors.qg.transpose(-1, -2) @ dout + factors.decay.unsqueeze(-1) * dstate
                 - factors.w.transpose(-1, -2) @ dcorrected)
    dqg = dout @ state.transpose(-1, -2)
    dkg = corrected @ dstate.transpose(-1, -2)
    dscore_qk = (dout @ corrected.transpose(-1, -2) * scale).tril().unsqueeze(-1)

    # The device forward forms a single right-hand side before applying Akk.
    # Differentiate that product using the actual corrected Value.
    dvalue_rhs = factors.akk.transpose(-1, -2) @ dcorrected
    dkey_rhs = -(dvalue_rhs @ state.transpose(-1, -2))
    dtriangular = -(dvalue_rhs @ corrected.transpose(-1, -2)).tril(-1)
    dscore_kk = (dtriangular * beta).unsqueeze(-1)
    key_i, key_j = k.unsqueeze(-2), k.unsqueeze(-3)
    query_i = q.unsqueeze(-2)
    score_kk = (key_i * key_j * between).sum(-1)
    dbeta_eff = (dkey_rhs * key_from_start + dvalue_rhs * v).sum(-1, keepdim=True)
    dbeta_eff = dbeta_eff + (dtriangular * score_kk).sum(-1, keepdim=True)
    dbeta = (dbeta_eff * beta * (1 - beta)).squeeze(-1)
    dv = dvalue_rhs * beta
    dkey_from_start = beta * dkey_rhs

    dq_hat = dqg * from_start * scale + (dscore_qk * between * key_j).sum(-2)
    dk_hat = (dkey_from_start * from_start + dkg * to_end
              + (dscore_kk * between * key_j).sum(-2)
              + (between * (dscore_qk * query_i + dscore_kk * key_i)).sum(-3))
    dq = q_rstd * (dq_hat - q * (q * dq_hat).sum(-1, keepdim=True))
    dk = k_rstd * (dk_hat - k * (k * dk_hat).sum(-1, keepdim=True))

    dbetween = between * (dscore_qk * query_i + dscore_kk * key_i) * key_j
    dkg_exponent = dkg * factors.kg
    dcumulative = (dqg * factors.qg + dkey_from_start * key_from_start - dkg_exponent
                   + dbetween.sum(-2) - dbetween.sum(-3))
    terminal = dkg_exponent.sum(-2) + factors.decay * (dstate * state).sum(-1)
    dcumulative = torch.cat((dcumulative[..., :-1, :],
                             dcumulative[..., -1:, :] + terminal.unsqueeze(-2)), dim=-2)
    dstep = dcumulative.flip(-2).cumsum(dim=-2).flip(-2)
    dg = lower_bound * dstep * gate_sigmoid * (1 - gate_sigmoid) * gate_scale
    da_log = (dg * biased_gate).sum(dim=(0, 2, 3))
    dd_bias = None if dt_bias is None else dg.sum(dim=(0, 2)).reshape_as(dt_bias)
    return dq, dk, dv, dg, dbeta, da_log, dd_bias, dstate_in


def packed_shard_reference(q, k, v, g, beta, *, A_log, cu_seqlens, start, end,
                           dt_bias=None, scale=None, lower_bound=-5.0, use_gate_in_kernel=True,
                           use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, return_h=False):
    """Run global zero-start recurrence and keep output and states for one rank."""
    pieces = []
    states, chunks = [], []
    for left, right in zip(cu_seqlens, cu_seqlens[1:]):
        if left >= end or right <= start:
            continue
        stop = min(end, right)
        inputs = [x[:, :, left:stop] for x in (q, k, v, g, beta)]
        first = max(left, start) - left
        saved = reference(*inputs, A_log=A_log, dt_bias=dt_bias, scale=scale, lower_bound=lower_bound,
                          use_gate_in_kernel=use_gate_in_kernel, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                          use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                          chunk_starts=range(first, stop - left, 32) if return_h else ())
        output, state = saved[:2]
        pieces.append(output[:, first:])
        states.append(state)
        if return_h:
            chunks.append(saved[2])
    outputs = (torch.cat(pieces, dim=1), torch.cat(states, dim=0))
    return (*outputs, torch.cat(chunks, dim=0)) if return_h else outputs


def check_saved_matrices(oracle, raw_inputs, a_log, boundaries, start, end, aqk, akk):
    actual_qk, actual_kk = aqk.cpu().double(), akk.cpu().double()
    expected_qk, expected_kk = torch.zeros_like(actual_qk), torch.zeros_like(actual_kk)
    cuts = [start, *(x for x in boundaries if start < x < end), end]
    for left, right in zip(cuts, cuts[1:]):
        for begin in range(left, right, 32):
            stop = min(begin + 32, right)
            rows = stop - begin
            inputs = [value[:, :, begin:stop] for value in raw_inputs]
            factors = oracle.chunk32_factors(*inputs, A_log=a_log)
            local = slice(begin - start, stop - start)
            expected_qk[:, :, local, :rows] = factors.aqk
            expected_kk[:, :, local, :rows] = factors.akk
            torch.testing.assert_close(actual_qk[:, :, local].triu(1),
                                       torch.zeros_like(actual_qk[:, :, local]), atol=0, rtol=0)
            torch.testing.assert_close(actual_kk[:, :, local].triu(1),
                                       torch.zeros_like(actual_kk[:, :, local]), atol=0, rtol=0)
            diagonal = actual_kk[:, :, local].diagonal(dim1=-2, dim2=-1)
            torch.testing.assert_close(diagonal, torch.ones_like(diagonal), atol=0, rtol=0)
    torch.testing.assert_close(actual_qk, expected_qk, atol=0.001, rtol=0.025)
    torch.testing.assert_close(actual_kk, expected_kk, atol=0.002, rtol=0.025)
    return (actual_qk - expected_qk).abs().max().item(), (actual_kk - expected_kk).abs().max().item()


def check_saved_prepare(raw_inputs, caches):
    q, k, _, _, beta = (x.cpu().double() for x in raw_inputs)
    q_rstd = torch.rsqrt(q.square().sum(-1) + 1e-6)
    k_rstd = torch.rsqrt(k.square().sum(-1) + 1e-6)
    expected = (q * q_rstd[..., None], k * k_rstd[..., None], q_rstd, k_rstd, beta.sigmoid())
    errors = {}
    for (name, cache), ref in zip(caches.items(), expected):
        got = cache.cpu().double()
        if name in ("q_hat", "k_hat"):
            torch.testing.assert_close(got, ref, atol=0.001, rtol=0.005)
        else:
            torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-5)
        errors[name + "_max_abs"] = (got - ref).abs().max().item()
    return " ".join(f"{name}={error:.8f}" for name, error in errors.items())


def check_saved_activations(oracle, raw_inputs, a_log, boundaries, start, end, caches):
    got = {name: cache.cpu().double() for name, cache in caches.items()}
    expected = {name: torch.empty_like(cache) for name, cache in got.items()}
    cuts = [start, *(x for x in boundaries if start < x < end), end]
    gate = raw_inputs[3].double()
    step_gate = -5.0 * (gate * a_log.double().exp()[None, :, None, None]).sigmoid()
    for left, right in zip(cuts, cuts[1:]):
        for begin in range(left, right, 32):
            stop = min(begin + 32, right)
            inputs = [value[:, :, begin:stop] for value in raw_inputs]
            factors = oracle.chunk32_factors(*inputs, A_log=a_log)
            local = slice(begin - start, stop - start)
            expected["gk"][:, :, local] = step_gate[:, :, begin:stop].cumsum(dim=2)
            expected["qg"][:, :, local] = factors.qg
            expected["kg"][:, :, local] = factors.kg
    torch.testing.assert_close(got["gk"], expected["gk"], atol=3e-6, rtol=3e-6)
    for name in ("qg", "kg"):
        torch.testing.assert_close(got[name], expected[name], atol=0.001, rtol=0.006)
    return " ".join(f"{name}_max_abs={(got[name] - ref).abs().max().item():.8f}" for name, ref in expected.items())


def check_saved_states(oracle, raw_inputs, a_log, boundaries, start, end, h, v_new,
                       saved_h0, aqk, qg, output):
    got_h = h.cpu()
    got_v = v_new.cpu().double()
    aqk = None if aqk is None else aqk.cpu().double()
    qg = None if qg is None else qg.cpu().double()
    expected_v = torch.empty_like(got_v)
    expected_h = torch.empty_like(got_h, dtype=torch.float64)
    from_cache = torch.empty_like(got_v) if aqk is not None and qg is not None else None
    cuts = [start, *(x for x in boundaries if start < x < end), end]
    chunk = 0
    for left, right in zip(cuts, cuts[1:]):
        sequence_start = max(boundary for boundary in boundaries if boundary <= left)
        state = torch.zeros_like(expected_h[:1])
        if sequence_start < left:
            prefix = [value[:, :, sequence_start:left] for value in raw_inputs]
            _, state = oracle.reference(*prefix, A_log=a_log)
        else:
            torch.testing.assert_close(got_h[chunk], torch.zeros_like(got_h[chunk]), atol=0, rtol=0)
        for begin in range(left, right, 32):
            stop = min(begin + 32, right)
            inputs = [value[:, :, begin:stop] for value in raw_inputs]
            local = slice(begin - start, stop - start)
            expected_h[chunk] = state[0]
            factors = oracle.chunk32_factors(*inputs, A_log=a_log)
            expected_v[:, :, local] = factors.u - factors.w @ state
            if from_cache is not None:
                local_aqk = aqk[:, :, local, :stop - begin]
                from_cache[:, :, local] = qg[:, :, local] @ got_h[chunk].double() + local_aqk @ got_v[:, :, local]
            _, state = oracle.reference(*inputs, A_log=a_log, initial_state=state)
            chunk += 1
    if saved_h0 is not None:
        torch.testing.assert_close(got_h[0], saved_h0.cpu()[0].bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(got_h.double(), expected_h, atol=0.02, rtol=0.02)
    torch.testing.assert_close(got_v, expected_v, atol=0.018, rtol=0.015)
    if from_cache is not None:
        torch.testing.assert_close(from_cache.transpose(1, 2), output, atol=0.0005, rtol=0.006)
    return (got_h.double() - expected_h).abs().max().item(), (got_v - expected_v).abs().max().item()


def check_saved_w(oracle, raw_inputs, a_log, boundaries, start, end, w, akk, k_hat, gk, beta_eff):
    got = w.cpu().double()
    inverse = akk.cpu().double()
    rhs = (k_hat.cpu().double() * gk.cpu().double().exp() * beta_eff.cpu().double().unsqueeze(-1))
    rhs = rhs.bfloat16().double()
    expected = torch.empty_like(got)
    from_cache = torch.empty_like(got)
    cuts = [start, *(x for x in boundaries if start < x < end), end]
    for left, right in zip(cuts, cuts[1:]):
        for begin in range(left, right, 32):
            stop = min(begin + 32, right)
            local = slice(begin - start, stop - start)
            inputs = [value[:, :, begin:stop] for value in raw_inputs]
            expected[:, :, local] = oracle.chunk32_factors(*inputs, A_log=a_log).w
            from_cache[:, :, local] = inverse[:, :, local, :stop - begin] @ rhs[:, :, local]
    torch.testing.assert_close(got, expected, atol=0.0015, rtol=0.008)
    torch.testing.assert_close(got, from_cache, atol=0.001, rtol=0.005)
    return (got - expected).abs().max().item()
