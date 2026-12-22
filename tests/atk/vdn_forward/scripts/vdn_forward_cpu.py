# SPDX-License-Identifier: BSD-3-Clause
"""Independent CPU oracle for the VDN alpha bridge, in value-by-key layout."""

import torch
import torch.nn.functional as F


def features(x, silu, norm):
    if silu:
        x = F.silu(x.float()).to(x.dtype)
    if norm:
        length = x.float().norm(dim=-1, keepdim=True).to(x.dtype).clamp_min(1e-6)
        x = (x.float() / length.float()).to(x.dtype)
    return x


@torch.no_grad()
def reference(q, k, v, beta, alpha, bounds, text_state=None, *, silu=False, qk_l2norm=False):
    """Solve the linear systems directly; use products across inclusive windows."""
    if any(x.device.type != "cpu" for x in (q, k, v, beta, alpha, bounds)):
        raise ValueError("reference expects CPU tensors")
    q = features(q, silu, qk_l2norm)
    k = features(k, silu, qk_l2norm)
    v = features(v, silu, False)
    frames, heads, _, dim = q.shape
    seed = torch.zeros(heads, dim, dim) if text_state is None else text_state.float()
    systems, injections = [], []
    for t in range(frames):
        key = k[t].float()
        weight = beta[t].unsqueeze(-1)
        gram = key.mT @ (weight.float() * key)
        systems.append(torch.eye(dim) + (gram + gram.mT) * 0.5)
        weighted_v = (v[t] * weight.to(v.dtype)).float()
        injections.append((weighted_v.mT @ key).to(v.dtype).float())

    def step(state, t):
        rhs = state * alpha[t].unsqueeze(-2) + injections[t]
        return torch.linalg.solve(systems[t].mT, rhs.mT).mT

    left = [seed]
    for t in range(frames):
        left.append(step(left[-1], t))
    right = [None] * frames + [seed]
    for t in reversed(range(frames)):
        right[t] = step(right[t + 1], t)
    decay = alpha.clamp_min(1e-12)
    out = []
    for t, (lo, hi) in enumerate(bounds.tolist()):
        lhs = left[lo] * decay[lo : t + 1].prod(0).unsqueeze(-2)
        rhs = right[hi + 1] * decay[t : hi + 1].prod(0).unsqueeze(-2)
        state = (lhs + rhs).to(q.dtype).float()
        out.append((q[t].float() @ state.mT).to(q.dtype))
    return torch.stack(out)


def apply_short_conv(case, frame_size, weights):
    """CPU oracle. Reproduce the feature dtype at the spatial output and each temporal tap."""
    height, width = frame_size
    frames, heads, tokens, dim = case[0].shape
    channels = heads * dim
    prepared = list(case)
    for idx, name in enumerate(("q", "k", "v")):
        if name not in weights:
            continue
        spatial_weight, temporal_weight = weights[name]
        dtype = case[idx].dtype
        volume = case[idx].transpose(2, 3).reshape(frames, channels, height, width).float()
        volume = volume.contiguous(memory_format=torch.channels_last)
        spatial = torch.nn.functional.conv2d(volume, spatial_weight.float(), padding=2, groups=channels)
        spatial = spatial.to(dtype).reshape(frames, heads, dim, tokens).transpose(2, 3)
        padded = torch.nn.functional.pad(spatial, (0, 0, 0, 0, 0, 0, 2, 2))
        accum = torch.zeros_like(spatial)
        taps = temporal_weight.reshape(heads, dim, 5).float()
        for tap in range(5):
            product = (padded[tap : tap + frames].float() * taps[None, :, None, :, tap]).to(dtype)
            accum = (accum.float() + product.float()).to(dtype)
        prepared[idx] = accum
    return prepared


@torch.no_grad()
def vdn_forward_golden(
    q, k, v, beta, bounds, frame_mean, down_weight, up_weight, dt_bias, a_log,
    text_k=None, text_v=None, text_beta=None, k_spatial=None, k_temporal=None,
    v_spatial=None, v_temporal=None, *, grid_h, grid_w, frame_tile=0,
):
    """CPU oracle for npu_vdn_forward. Frame tiling does not affect the equations."""
    frames, heads, _, dim = q.shape
    hidden = F.linear(frame_mean.float(), down_weight.float())
    delta = F.linear(hidden, up_weight.float()) + dt_bias.float()
    alpha = torch.exp(-a_log.float().exp()[None, :, None] * F.softplus(delta.reshape(frames, heads, dim)))
    state = None
    if text_k is not None:
        key = F.normalize(F.silu(text_k), dim=-1, eps=1e-6).transpose(0, 1).float()
        value = (F.silu(text_v) * text_beta.T.unsqueeze(-1)).transpose(0, 1)
        gram = (key * text_beta.float().unsqueeze(-1)).mT @ key
        matrix = torch.eye(dim) + 0.5 * (gram + gram.mT)
        cross = (value.float().mT @ key).to(q.dtype).float()
        state = 0.5 * torch.linalg.solve(matrix.mT, cross.mT).mT
    case = (q, k, v, beta, alpha, bounds, state)
    if k_spatial is not None:
        weights = {"k": (k_spatial, k_temporal), "v": (v_spatial, v_temporal)}
        case = apply_short_conv(case, (grid_h, grid_w), weights)
    return reference(*case, silu=True, qk_l2norm=True)
