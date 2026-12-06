"""CPU reference for one layer of KDA RecoverSSM commit and convolution compaction."""

import torch


def snapshot_errors(actual, expected):
    """Return absolute errors and an elementwise failure mask for stored state snapshots."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("State snapshots must have matching shape and dtype")
    if actual.dtype == torch.bfloat16:
        threshold, err = 2**-8, 2**-8 + 2**-14
    elif actual.dtype == torch.float32:
        threshold = err = 2**-14
    else:
        raise ValueError(f"Unsupported state snapshot dtype: {actual.dtype}")

    golden = expected.double()
    magnitude = golden.abs()
    difference = (actual.double() - golden).abs()
    limit = torch.where(magnitude >= threshold, err * (magnitude + 1e-7), err)
    return difference, ~torch.isfinite(difference) | (difference > limit)


def replay_layer(initial_state, conv_state, correction, packed_kg, requests, layout):
    """Replay the input dtype's values in FP32, rounding only when a snapshot is stored."""
    state_out = initial_state.clone()
    conv_out = conv_state.clone()
    source_history = conv_state if layout == "pcw" else conv_state.transpose(1, 2)
    target_history = conv_out if layout == "pcw" else conv_out.transpose(1, 2)
    width = source_history.size(2) - correction.size(2) + 1
    key, log_decay = packed_kg.float().unbind(dim=-2)
    value_heads, key_heads = initial_state.size(1), key.size(1)
    if key_heads < 1 or value_heads < 1 or value_heads % key_heads:
        raise ValueError(f"Expected HV to be a positive multiple of HK, got HV={value_heads}, HK={key_heads}")
    decay = log_decay.exp()
    if value_heads != key_heads:
        group = value_heads // key_heads
        key = key.repeat_interleave(group, dim=1)
        decay = decay.repeat_interleave(group, dim=1)
    correction = correction.float()

    blocks, _, tokens, _ = correction.shape
    for src, steps, dst, boundary, cut in requests:
        if not (0 < steps <= tokens and 0 <= src < blocks and 0 <= dst < blocks):
            continue
        if boundary == -1:
            if cut != 0:
                continue
        elif not (0 <= boundary < blocks and boundary != dst and 0 < cut <= steps):
            continue
        live = initial_state[src].float()
        for t in range(steps):
            live = (live * decay[src, :, t].unsqueeze(-2)
                    + correction[src, :, t].unsqueeze(-1) * key[src, :, t].unsqueeze(-2))
            if boundary >= 0 and t + 1 == cut:
                state_out[boundary].copy_(live)
        state_out[dst].copy_(live)
        target_history[dst, :, :width].copy_(source_history[src, :, steps - 1:steps - 1 + width])
        if boundary >= 0:
            target_history[boundary, :, :width].copy_(source_history[src, :, cut - 1:cut - 1 + width])
    return state_out, conv_out
