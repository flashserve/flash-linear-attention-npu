# SPDX-License-Identifier: BSD-3-Clause
"""Deterministic inputs shared by the CPU, device and performance checks."""

import torch

from .reference import reference


def make_case(frames, heads, tokens, dtype, *, text=True, strided=True, seed=431):
    rng = torch.Generator().manual_seed(seed)

    def feature(normalize):
        value = torch.randn(frames, tokens, heads, 128, generator=rng)
        if normalize:
            value = torch.nn.functional.normalize(value, dim=-1)
        value = value.to(dtype).transpose(1, 2)
        return value if strided else value.contiguous()

    q, k, v = feature(True), feature(True), feature(False)
    beta = torch.rand(frames, heads, tokens, generator=rng).to(dtype)
    alpha = torch.rand(frames, heads, 128, generator=rng) * 0.2 + 0.79
    row = torch.arange(frames)
    bounds = torch.stack(((row - 1).clamp_min(0), (row + 1).clamp_max(frames - 1)), 1)
    state = torch.randn(heads, 128, 128, generator=rng) * 0.025 if text else None
    return q, k, v, beta, alpha, bounds, state


def check(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError("public output must preserve the feature shape and dtype")
    diff = actual.cpu().float() - expected.float()
    rel = (diff.norm() / expected.float().norm().clamp_min(1e-12)).item()
    peak = (diff.abs().max() / expected.float().abs().max().clamp_min(1e-12)).item()
    limits = (0.007, 0.04) if actual.dtype == torch.bfloat16 else (0.0002, 0.0004)
    if not (rel < limits[0] and peak < limits[1]):
        raise AssertionError(f"relative L2 {rel}, peak-normalized error {peak}, limits {limits}")
    return rel, peak


def expected(case, silu=True, norm=True):
    return reference(*case, silu=silu, qk_l2norm=norm)


def short_conv_weights(heads, dtype, seed=915):
    """Independent spatial and temporal depthwise weights for the released K/V path."""
    rng = torch.Generator().manual_seed(seed)
    channels = heads * 128
    return {
        name: (
            (torch.randn(channels, 1, 5, 5, generator=rng) * 0.2).to(dtype),
            (torch.randn(channels, 5, generator=rng) * 0.4).to(dtype),
        )
        for name in ("k", "v")
    }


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


def projected_case(frames, heads, grid, length, device, *, width=128, convolution=True, seed=714, frame_tile=None):
    """Build public inputs and an independent CPU result for the fused entry."""
    rng = torch.Generator().manual_seed(seed)

    def sample(*shape):
        return torch.randn(shape, generator=rng)

    bf = torch.bfloat16
    case = list(make_case(frames, heads, grid[0] * grid[1], bf, seed=seed, text=False))
    # A single excluded frame leaves non-trivial exterior states in short clips.
    case[5] = torch.arange(frames)[:, None].expand(frames, 2).contiguous()
    mean = sample(frames, width)
    down = (sample(128, width) * 0.015).to(bf)
    up = (sample(heads * 128, 128) * 0.08).to(bf)
    bias = sample(heads * 128) - 4
    rate = sample(heads)
    delta = torch.nn.functional.linear(torch.nn.functional.linear(mean, down.float()), up.float()) + bias
    case[4] = torch.exp(-rate.exp()[None, :, None] * torch.nn.functional.softplus(delta.reshape(frames, heads, 128)))
    kwargs = dict(
        frame_mean=mean.to(device),
        down_weight=down.to(device),
        up_weight=up.to(device),
        dt_bias=bias.to(device),
        a_log=rate.to(device),
        frame_tile=frame_tile,
    )
    if length:
        packed = sample(length, heads, 3, 128).to(bf)
        gates = sample(length, heads + 2).sigmoid().to(bf)
        key, value, gate = packed[:, :, 0], packed[:, :, 2], gates[:, 1 : heads + 1]
        key = torch.nn.functional.normalize(torch.nn.functional.silu(key), dim=-1, eps=1e-6).transpose(0, 1)
        value = (torch.nn.functional.silu(value) * gate.unsqueeze(-1)).transpose(0, 1)
        k = key.float()
        gram = (k * gate.T.float().unsqueeze(-1)).mT @ k
        matrix = torch.eye(128) + 0.5 * (gram + gram.mT)
        cross = (value.float().mT @ k).to(bf).float()
        case[6] = 0.5 * torch.linalg.solve(matrix.mT, cross.mT).mT
        packed = packed.to(device)
        gates = gates.to(device)
        kwargs.update(text_k=packed[:, :, 0], text_v=packed[:, :, 2], text_beta=gates[:, 1 : heads + 1])
    weights = short_conv_weights(heads, bf) if convolution else {}
    if convolution:
        kwargs.update(
            frame_size=grid, short_conv={name: tuple(t.to(device) for t in pair) for name, pair in weights.items()}
        )
    args = (*[t.to(device) for t in case[:4]], case[5])
    return args, kwargs, expected(apply_short_conv(case, grid, weights) if convolution else case)
