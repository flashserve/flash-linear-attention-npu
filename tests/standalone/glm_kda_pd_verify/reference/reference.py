"""Sequential CPU golden for the frozen A5 ordinary Verify contract.

The state recurrence is deliberately independent of the device implementation.
The three BF16 boundaries are convolution, core readout, and gated output.
"""
import torch
import torch.nn.functional as F


def _unit(value):
    square = value.square().sum(-1, keepdim=True)
    return value * torch.where(square > 0, square, 1.0).rsqrt()


@torch.no_grad()
def reference(qkv, g1, beta, g2, conv_taps, conv_history, a_log, dt_bias,
              norm_weight, checkpoint, query_start_loc, state_indices,
              conv_num_accepted, correction, key_gate, decay_cache,
              normalized_key_cache, *, lower_bound=-5.0, norm_eps=1e-6):
    """Return gated; update only history and the four candidate records."""
    if any(t.device.type != 'cpu' for t in (qkv, checkpoint, conv_history)):
        raise ValueError('The golden must run on CPU')
    output = torch.zeros_like(g2)
    for row, page in enumerate(state_indices.tolist()):
        first, last = query_start_loc[row:row + 2].tolist()
        if page == 0 or first == last:
            continue
        accepted = max(0, min(5, int(conv_num_accepted[row]) - 1))
        window = torch.cat((conv_history[page, accepted:accepted + 3], qkv[first:last]))
        conv_history[page, :last - first + 2].copy_(window[1:])
        state = checkpoint[page].float()
        for step, token in enumerate(range(first, last)):
            convolved = F.silu((window[step:step + 4].float() * conv_taps.float()).sum(0))
            q_raw, k_raw, value = convolved.bfloat16().float().reshape(3, 96, 128).unbind()
            query, key = _unit(q_raw) * (128 ** -0.5), _unit(k_raw)
            decay = (lower_bound * torch.sigmoid(
                a_log.exp()[:, None] * (g1[0, token].float() + dt_bias.reshape(96, 128)))).exp()
            decayed = state * decay[:, None, :]
            update = beta[0, token].float().sigmoid()[:, None] * (
                value - (decayed * key[:, None, :]).sum(-1))
            state = decayed + update[:, :, None] * key[:, None, :]
            core = (state * query[:, None, :]).sum(-1).bfloat16().float()
            normalized = core * (core.square().mean(-1, keepdim=True) + norm_eps).rsqrt()
            output[token].copy_(normalized * norm_weight.float() * g2[token].float().sigmoid())
            correction[row, :, step].copy_(update)
            key_gate[row, :, step, :128].copy_(k_raw)
            decay_cache[row, :, step].copy_(decay)
            normalized_key_cache[row, :, step].copy_(key)
    return output
