"""Independent, sequential PyTorch CPU reference for the ordinary PD segment."""

import torch
import torch.nn.functional as F


def unit_vector(x):
    squared = (x * x).sum(-1, keepdim=True)
    return x * torch.where(squared > 0, squared, 1.0).rsqrt()


@torch.no_grad()
def reference(
    qkv,
    g1,
    beta,
    g2,
    taps,
    history,
    a_log,
    bias,
    gamma,
    checkpoint,
    starts,
    pages,
    accepted,
    correction,
    key_gate,
    decay_cache,
    normalized_key,
    *,
    lower_bound=-5.0,
    norm_eps=1e-6,
):
    """Consume CPU tensors, update history and records in place and return gated BF16."""
    assert qkv.device.type == "cpu"
    output = torch.zeros_like(g2)
    for row, page in enumerate(pages.tolist()):
        first, last = starts[row : row + 2].tolist()
        if not page or first == last:
            continue
        start = max(0, min(5, int(accepted[row]) - 1))
        window = torch.cat((history[page, start : start + 3], qkv[first:last]))
        history[page, : last - first + 2].copy_(window[1:])
        state = checkpoint[page].float()
        for step, token in enumerate(range(first, last)):
            convolved = F.silu(
                (window[step : step + 4].float() * taps.float()).sum(0)
            ).to(qkv.dtype)
            q, k, v = convolved.reshape(3, 64, 128).float().unbind()
            q = unit_vector(q) * 128**-0.5
            key_gate[row, :, step, :128].copy_(k)
            k = unit_vector(k)
            decay = (
                lower_bound
                * torch.sigmoid(
                    a_log.exp()[:, None] * (g1[0, token].float() + bias.view(64, 128))
                )
            ).exp()
            state = state * decay[:, None, :]
            update = beta[0, token].float().sigmoid()[:, None] * (
                v - (state * k[:, None, :]).sum(-1)
            )
            correction[row, :, step].copy_(update)
            decay_cache[row, :, step].copy_(decay)
            normalized_key[row, :, step].copy_(k)
            state = state + update[:, :, None] * k[:, None, :]
            core = (state * q[:, None, :]).sum(-1).to(qkv.dtype).float()
            rms = (core.square().mean(-1, keepdim=True) + norm_eps).rsqrt()
            output[token].copy_(
                core * rms * gamma.float() * g2[token].float().sigmoid()
            )
    return output
