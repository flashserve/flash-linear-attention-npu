# SPDX-License-Identifier: BSD-3-Clause
"""Chunk-local reverse mode for the GDN2 Ascend C forward operator."""

from typing import NamedTuple, Optional

import torch


class Options(NamedTuple):
    scale: float
    chunk: int
    normalize: bool
    raw: bool
    sigmoid: bool
    negative: bool
    lower: Optional[float]
    vk: bool
    final: bool
    cache: bool


def _coefficients(inputs, opt, valid):
    """Form all chunk transitions in a batch, including independent packed sequences."""
    q, k, v, g, b, w, alpha, bias = inputs
    q, k, v, g, b, w = (x.transpose(1, 2) for x in (q, k, v, g, b, w))
    if opt.normalize:
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    if opt.raw:
        if bias is not None:
            g = g + bias.view(-1, 1, g.size(-1))
        if opt.lower is None:
            log_sp = torch.where(g < -16, g, torch.nn.functional.softplus(g.clamp_min(-16)).log())
            g = -(alpha.view(-1, 1, 1) + log_sp).clamp_max(12).exp()
        else:
            if alpha is not None:
                g = g * alpha.view(-1, 1, 1).clamp_max(88).exp()
            g = opt.lower * g.sigmoid()
    if opt.sigmoid:
        b = b.sigmoid() * (2 if opt.negative else 1)
        w = w.sigmoid()

    # Decay from j to i excludes j. Mask before exp so a -1000 reset
    # cannot overflow an unused upper-triangle entry or its derivative.
    if valid is not None:
        g = g.masked_fill(~valid[:, None, :, None], 0.)
    prefix = g.cumsum(-2)
    length = g.size(-2)
    pos = torch.arange(length, device=g.device)
    future = pos[:, None] < pos[None, :]
    diff = prefix.unsqueeze(-2) - prefix.unsqueeze(-3)
    weights = diff.masked_fill(future[..., None], -float("inf")).exp()
    weighted_keys = weights * k.unsqueeze(-3)
    erase = k * b
    feedback = -(weighted_keys * erase.unsqueeze(-2)).sum(-1).tril(-1)
    score = (weighted_keys * q.unsqueeze(-2)).sum(-1)
    decay = prefix.exp()
    # (I-F)^-1 = (I+F)(I+F^2)... since strictly lower F^length = 0.
    inv = torch.eye(length, device=g.device, dtype=g.dtype) + feedback
    for _ in range(1, (length - 1).bit_length()):
        feedback = feedback @ feedback
        inv = inv + feedback @ inv
    return inv, w * v, decay * erase, opt.scale * q * decay, opt.scale * score, decay[..., -1, :, None], weighted_keys[..., -1, :, :]


def _backward_batch(leaves, state, incoming, carry, opt, valid, batch, blocks):
    # Vectorize the large K-dependent part of the adjoint. Only the compact
    # state carry has a block-to-block dependency. No graph is retained for
    # the triangular solve or state propagation across different batches.
    with torch.enable_grad():
        coeff = _coefficients(leaves, opt, valid)
    inv, write, erase, query, score, decay, last = (t.detach() for t in coeff)
    rhs = write - erase @ state
    residual = inv @ rhs
    dq = incoming @ state.transpose(-1, -2)
    ds = incoming @ residual.transpose(-1, -2)
    dw = inv.transpose(-1, -2) @ (score.transpose(-1, -2) @ incoming)
    past = query.transpose(-1, -2) @ incoming - erase.transpose(-1, -2) @ dw
    # Adjoint of R = inv @ (write - erase @ S_in).
    proj = inv.transpose(-1, -2) @ last
    def split(t):
        return t.reshape(batch, blocks, *t.shape[1:]).unbind(1)
    tails, decays, projections, erases = map(split, (past, decay, proj, erase))
    ends = []
    for j in range(blocks - 1, -1, -1):
        ends.append(carry)
        carry = tails[j] + decays[j] * carry - erases[j].transpose(-1, -2) @ (projections[j] @ carry)
    end = torch.stack(ends[::-1], dim=1).flatten(0, 1)
    dr = score.transpose(-1, -2) @ incoming + last @ end
    dw = dw + proj @ end
    gradients = (dr @ rhs.transpose(-1, -2), dw, -(dw @ state.transpose(-1, -2)), dq, ds,
                 (end * state).sum(-1, keepdim=True), residual @ end.transpose(-1, -2))
    indices = [i for i, x in enumerate(leaves) if x is not None]
    active = [(c, d) for c, d in zip(coeff, gradients) if c.requires_grad]
    values = torch.autograd.grad([c for c, _ in active], [leaves[i] for i in indices],
                                 [d for _, d in active])
    return carry, zip(indices, values)


class ChunkGdn2(torch.autograd.Function):
    """Keep entry states in the graph or regenerate them with the same kernel."""

    @staticmethod
    def forward(ctx, q, k, v, g, b, w, initial, alpha, bias, cu, cpu, opt, launch):
        inputs = (q, k, v, g, b, w, initial, alpha, bias)
        out, final, history = launch(inputs, opt.final, False, opt.cache)
        ctx.save_for_backward(*inputs, cu, cpu, history)
        ctx.opt = opt
        ctx.launch = None if opt.cache else launch
        ctx.set_materialize_grads(False)
        return out, final

    @staticmethod
    def backward(ctx, dout, dfinal):
        q, k, v, g, b, w, initial, alpha, bias, cu, cpu, history = ctx.saved_tensors
        opt = ctx.opt
        data = (q, k, v, g, b, w)
        if history is None:
            _, _, history = ctx.launch((*data, initial, alpha, bias), False, False, True)
        grads = [torch.zeros_like(x) if x is not None and ctx.needs_input_grad[i] else None
                 for i, x in enumerate((*data, initial, alpha, bias))]
        # Limit pairwise decay temporaries to about 32 MiB apiece.
        # Split along batch and head as well as chunk, even for very long inputs.
        batch, length, heads, keys = q.shape
        values = v.size(-1)
        limit = max(1, (8 << 20) // (keys * opt.chunk ** 2))
        if cu is None:
            ranges = [(i, min(batch, i + limit), 0, length, 0)
                      for i in range(0, batch, limit)]
        else:
            offsets = cpu.tolist()
            ranges = []
            base = 0
            for i, (a, z) in enumerate(zip(offsets, offsets[1:])):
                ranges.append((i, i + 1, a, z, base))
                base += (z - a + opt.chunk - 1) // opt.chunk
        for first, stop, start, end, base in ranges:
            group = stop - first
            count = (end - start + opt.chunk - 1) // opt.chunk
            batches = slice(first, stop) if cu is None else slice(0, 1)
            head_tile = max(1, limit // group)
            for h in range(0, heads, head_tile):
                width = min(head_tile, heads - h)
                hs = slice(h, h + width)
                seq = (slice(first, stop), hs)
                if dfinal is None:
                    carry = q.new_zeros((group, width, keys, values), dtype=torch.float32)
                else:
                    carry = dfinal[seq]
                    if opt.vk:
                        carry = carry.transpose(-1, -2)
                block_tile = max(1, limit // (group * width))
                for right in range(count, 0, -block_tile):
                    left = max(0, right - block_tile)
                    blocks = right - left
                    pos = start + left * opt.chunk
                    length = min(end, start + right * opt.chunk) - pos
                    part = (batches, slice(pos, pos + length), hs)
                    chunk = min(opt.chunk, length)
                    def pack(t):
                        x = t[part].float()
                        if length < blocks * chunk:
                            x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, blocks * chunk - length))
                        return x.reshape(group * blocks, chunk, width, -1)
                    valid = None
                    if length < blocks * chunk:
                        valid = (torch.arange(blocks * chunk, device=q.device) < length).view(blocks, chunk)
                        valid = valid.repeat(group, 1)
                    entry = history[batches, base + left:base + right, hs].flatten(0, 1)
                    if opt.vk:
                        entry = entry.transpose(-1, -2)
                    tensors = [pack(x) for x in data]
                    tensors += [alpha[hs] if alpha is not None else None,
                                bias.view(heads, keys)[hs] if bias is not None else None]
                    leaves = [None if x is None else x.detach().requires_grad_(True) for x in tensors]
                    incoming = torch.zeros_like(tensors[2]) if dout is None else pack(dout)
                    carry, results = _backward_batch(leaves, entry, incoming.transpose(1, 2),
                                                     carry, opt, valid, group, blocks)
                    for index, value in results:
                        if index < 6:
                            if grads[index] is not None:
                                grads[index][part].copy_(value.reshape(group, -1, width, value.size(-1))[:, :length])
                        elif grads[index + 1] is not None:
                            grads[index + 1].view(heads, -1)[hs].add_(value.reshape(width, -1))
                if grads[6] is not None:
                    grads[6][seq].copy_(carry.transpose(-1, -2) if opt.vk else carry)
        return (*grads, None, None, None, None)
