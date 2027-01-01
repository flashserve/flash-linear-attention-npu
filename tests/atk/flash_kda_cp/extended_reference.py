# SPDX-License-Identifier: BSD-3-Clause
"""Natural-order CPU oracle. No CP plan, tiling or kernel helpers."""
import torch


def reference(q, k, v, g, beta, edges, *, norm=True, raw=True, bound=-5.,
              logits=True, alpha=None, bias=None, seeds=None, mask=None,
              cuts=(), scale=128 ** -.5):
    q, k, v, g, beta = [x.double() for x in (q, k, v, g, beta)]
    if norm:
        q, k = (x / torch.sqrt((x*x).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    hv = v.shape[1]
    ratio = hv // q.shape[1]
    q, k = (x.repeat_interleave(ratio, 1) for x in (q, k))
    if raw:
        a = 1 if alpha is None else alpha.double().exp()[:, None]
        if bias is not None:
            g = g + bias.double().reshape(hv, 128)
        g = -a * torch.nn.functional.softplus(g) if bound is None else bound * (a*g).sigmoid()
    beta = beta.sigmoid() if logits else beta
    checkpoints, out = {}, torch.empty_like(v)
    for n, (begin, end) in enumerate(zip(edges, edges[1:])):
        h = torch.zeros(hv, 128, 128, dtype=torch.float64)
        if seeds is not None and (mask is None or mask[n]):
            h.copy_(seeds[n])
        for t in range(begin, end):
            h.mul_(g[t].exp()[..., None])
            update = (v[t] - (k[t, :, :, None]*h).sum(1)) * beta[t, :, None]
            h.add_(k[t, :, :, None] * update[:, None, :])
            out[t] = (q[t, :, :, None]*h).sum(1) * scale
            if t+1 in cuts:
                checkpoints[t+1] = h.clone()
    return out, checkpoints
