"""Independent CPU oracle for the GLM-5.3-Flash RecoverSSM layer."""

import torch
import torch.nn.functional as F


def _unit(vector, cached=False):
    square = vector.square().sum(-1, keepdim=True)
    denominator = torch.where(square > 0, square, 1.0) if cached else square + 1e-6
    return vector * denominator.rsqrt()


@torch.no_grad()
def run(hidden, in_weight, decay_b, gate_b, conv_weight, a_log, dt_bias,
        norm_weight, out_weight, conv_state, checkpoint, correction, key_gate,
        starts, pages, conv_accepted, record_rows, pending, lower_bound, norm_eps,
        *, decay_cache=None, normalized_key_cache=None, store_raw_gate=True):
    """Return out, observable state and record snapshots, including the supplied derived caches."""
    if hidden.device.type != "cpu":
        raise ValueError("reference inputs must be on CPU")
    _, heads, dim, _ = checkpoint.shape
    width = heads * dim
    conv = conv_state.clone()
    states = checkpoint.clone()
    us = correction.clone()
    kg = key_gate.clone()
    ds = decay_cache.clone() if decay_cache is not None else None
    keys = normalized_key_cache.clone() if normalized_key_cache is not None else None
    if keys is not None and ds is None:
        raise ValueError("normalized_key_cache requires decay_cache")
    merged = F.linear(hidden.float(), in_weight.float()).bfloat16()
    qkv, beta, fa, ga = merged.split((3 * width, heads, dim, dim), dim=-1)
    raw = F.linear(fa.float(), decay_b.float()).bfloat16().reshape(-1, heads, dim)
    gate = F.linear(ga.float(), gate_b.float()).bfloat16().reshape(-1, heads, dim)
    key_bias = dt_bias.float().reshape(heads, dim)
    alpha = a_log.float().exp().reshape(heads, 1)

    def decay(raw_gate):
        return torch.exp(lower_bound * torch.sigmoid(alpha * (raw_gate.float() + key_bias)))

    gated = hidden.new_zeros(hidden.shape[0], heads, dim)
    taps = conv_weight.float().reshape(3 * width, 4)
    for b, page in enumerate(pages.tolist()):
        begin, end = starts[b:b + 2].tolist()
        if page <= 0 or begin == end:
            continue
        row = b if record_rows is None else int(record_rows[b])
        state = checkpoint[page].float().clone()
        count = (int(pending[row]) if row >= 0 else 0) if pending is not None else int(conv_accepted[b])
        if pending is not None and count:
            for t in range(count):
                key, raw_gate = key_gate[row, :, t].float().split(dim, dim=-1)
                d = ds[row, :, t].float() if ds is not None else decay(raw_gate)
                k = keys[row, :, t].float() if keys is not None else _unit(key, ds is not None)
                state = state * d[:, None, :]
                state += correction[row, :, t, :, None] * k[:, None, :]
            states[page].copy_(state)
        offset = max(0, count - 1)
        window = torch.cat((conv_state[page, :, offset:offset + 3].T,
                            qkv[begin:end]), dim=0)
        conv[page, :, :end - begin + 2].copy_(window[1:].T)
        mac = (window.unfold(0, 4, 1).float() * taps).sum(-1)
        filtered = F.silu(mac).bfloat16().float().reshape(-1, 3, heads, dim)
        for i, t in enumerate(range(begin, end)):
            q, k, v = filtered[i]
            kn = _unit(k, ds is not None)
            state = state * decay(raw[t])[:, None, :]
            u = beta[t].float().sigmoid()[:, None] * (v - (state * kn[:, None, :]).sum(-1))
            state += u[:, :, None] * kn[:, None, :]
            if row >= 0:
                us[row, :, i] = u
                kg[row, :, i, :dim] = k
                if ds is None or store_raw_gate:
                    kg[row, :, i, dim:] = raw[t]
                if ds is not None:
                    ds[row, :, i] = decay(raw[t])
                if keys is not None:
                    keys[row, :, i] = kn
            y = (state * (_unit(q, ds is not None) * dim ** -0.5)[:, None, :]).sum(-1).bfloat16().float()
            rstd = torch.rsqrt(y.square().mean(-1, keepdim=True) + norm_eps)
            gated[t] = y * rstd * norm_weight.float() * gate[t].float().sigmoid()
    out = F.linear(gated.flatten(1).float(), out_weight.float()).bfloat16()
    return (out, conv, states, us, kg) + tuple(cache for cache in (ds, keys) if cache is not None)
