"""CPU reference for one layer of KDA RecoverSSM commit and convolution compaction."""

import torch


def _fused_fp32_sum(product, decayed):
    """Round an exact FP64 product plus an FP32 accumulator once to FP32."""
    addend = decayed.double()
    total = product + addend
    # TwoSum recovers the signed error when the FP64 addition itself rounded.
    part = total - product
    error = (product - (total - part)) + (addend - part)
    # Round an inexact FP64 sum to odd before narrowing. This preserves which
    # side of an FP32 midpoint the exact sum lies on, including subnormals.
    adjust = ((total.view(torch.int64) & 1) == 0) & (error != 0) & total.isfinite()
    direction = torch.copysign(torch.full_like(total, torch.inf), error)
    return torch.where(adjust, torch.nextafter(total, direction), total).float()


def replay_layer(initial_state, conv_state, correction, packed_kg, requests, layout, *, fused_fp32=False):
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
    if fused_fp32:
        # FP32 operands multiply exactly in FP64. Round the correction term only after adding the decayed state.
        correction, key = correction.double(), key.double()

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
            decayed = live * decay[src, :, t].unsqueeze(-2)
            update = correction[src, :, t].unsqueeze(-1) * key[src, :, t].unsqueeze(-2)
            live = _fused_fp32_sum(update, decayed) if fused_fp32 else decayed + update
            if boundary >= 0 and t + 1 == cut:
                state_out[boundary].copy_(live)
        state_out[dst].copy_(live)
        target_history[dst, :, :width].copy_(source_history[src, :, steps - 1:steps - 1 + width])
        if boundary >= 0:
            target_history[boundary, :, :width].copy_(source_history[src, :, cut - 1:cut - 1 + width])
    return state_out, conv_out


# Python argument order for the five TensorLists.
PAGE_DTYPES = (
    (torch.float16, torch.bfloat16),
    (torch.float32, torch.bfloat16),
    (torch.float32,),
    (torch.bfloat16,),
    (torch.bfloat16,),
)


@torch.no_grad()
def commit_reference(conv_layers, state_layers, correction_layers, normalized_key_layers,
                     decay_layers, state_indices, commit_lens, final_state_indices,
                     state_commit_lens=None, boundary_commit_lens=None,
                     boundary_state_indices=None, boundary_recovery_lens=None,
                     *, align_mode=False, null_block_id=-1, fused_fp32=False):
    """CPU model. Layer views resolve the device base/stride tables; writes are in-place."""
    groups = (conv_layers, state_layers, correction_layers, normalized_key_layers, decay_layers)
    if not state_layers or any(len(group) != len(state_layers) for group in groups):
        raise ValueError("Expected the same positive layer count for all page types")
    for group, allowed in zip(groups, PAGE_DTYPES):
        first = group[0]
        for page in group:
            if (page.device.type != "cpu" or page.dtype not in allowed
                    or page.shape != first.shape or page.dtype != first.dtype):
                raise ValueError("Expected matching CPU pages within each layer group")
    blocks, hv, v, k = state_layers[0].shape
    records, hk, slots, key_dim = normalized_key_layers[0].shape
    batch = state_indices.numel()
    width = conv_layers[0].shape[-1] - slots + 1
    if (min(blocks, hv, hk, batch, width) <= 0 or records < batch or hv % hk
            or (v, k, key_dim) != (128, 128, 128)
            or decay_layers[0].shape != normalized_key_layers[0].shape
            or correction_layers[0].shape != (records, hv, slots, v)
            or conv_layers[0].ndim != 3 or conv_layers[0].shape[0] != blocks
            or conv_layers[0].shape[1] < 1):
        raise ValueError("Incompatible page dimensions")
    vectors = [state_indices, commit_lens, final_state_indices]
    if align_mode:
        vectors.extend([state_commit_lens, boundary_commit_lens,
                        boundary_state_indices, boundary_recovery_lens])
    if any(x is None or x.device.type != "cpu" or x.dtype != torch.int32
           or x.shape != (batch,) for x in vectors):
        raise ValueError("Expected one CPU INT32[B] vector for each active plan field")
    plan = []
    for b in range(batch):
        src, steps, dst = (int(x[b]) for x in vectors[:3])
        if steps == 0 or min(src, dst) <= null_block_id:
            continue
        if not (0 <= src < blocks and 0 <= dst < blocks and 0 < steps <= slots):
            raise ValueError("Invalid active commit row")
        boundary, cut = None, 0
        if align_mode:
            ordinary, aligned, index, length = (int(x[b]) for x in vectors[3:])
            if (ordinary, aligned) == (0, steps):
                if not (null_block_id < index < blocks and index >= 0 and 1 <= length <= steps
                        and (index != dst or length == steps)):
                    raise ValueError("Invalid boundary snapshot")
                boundary, cut = index, length
            elif (ordinary, aligned) != (steps, 0):
                raise ValueError("Invalid ordinary/boundary length partition")
        plan.append((b, src, steps, dst, boundary, cut))
    for conv, state, correction, key, decay in zip(*groups):
        for b, src, steps, dst, boundary, cut in plan:
            # Capture both overlapping source windows before either destination is written.
            history = conv[src].clone()
            live = state[src].float()
            for t in range(steps):
                keys = key[b, :, t].float().repeat_interleave(hv // hk, dim=0).unsqueeze(-2)
                scales = decay[b, :, t].float().repeat_interleave(hv // hk, dim=0).unsqueeze(-2)
                corr = correction[b, :, t].float().unsqueeze(-1)
                decayed = live * scales
                if fused_fp32:
                    live = _fused_fp32_sum(corr.double() * keys.double(), decayed)
                else:
                    live = decayed + corr * keys
                if boundary is not None and t + 1 == cut and boundary != dst:
                    state[boundary].copy_(live)
                    conv[boundary, :, :width].copy_(history[:, cut - 1:cut - 1 + width])
            state[dst].copy_(live)
            conv[dst, :, :width].copy_(history[:, steps - 1:steps - 1 + width])


def golden(conv, state, correction, normalized_key, decay, state_indices, commit_lens,
           final_state_indices, state_commit_lens=None, boundary_commit_lens=None,
           boundary_state_indices=None, boundary_recovery_lens=None, *, align_mode=False,
           null_block_id=-1, fused_fp32=False):
    """CPU adapter: each page list contains the actual strided layer views."""
    commit_reference(conv, state, correction, normalized_key, decay, state_indices, commit_lens,
                     final_state_indices, state_commit_lens, boundary_commit_lens,
                     boundary_state_indices, boundary_recovery_lens, align_mode=align_mode,
                     null_block_id=null_block_id, fused_fp32=fused_fp32)
    return state, conv


def snapshot_metrics(actual, golden):
    """Compute L1 floating-point metrics on one written state region."""
    if actual.shape != golden.shape or actual.numel() == 0:
        raise ValueError("Expected matching, nonempty state regions")
    if actual.dtype not in (torch.float32, torch.bfloat16) or not golden.is_floating_point():
        raise ValueError("Expected FP32/BF16 output and a floating-point golden")
    if golden.device.type != "cpu":
        raise ValueError("Expected CPU golden")
    a, g = actual.detach().cpu().double(), golden.detach().double()
    if not (torch.isfinite(g).all() and torch.isfinite(a).all()):
        raise ValueError("Nonfinite value in computed state region")
    delta = (a - g).abs()
    relative = delta / (g.abs() + 1e-7)
    return {"MARE": relative.max().item(),
            "MERE": relative.mean().item(),
            "RMSE": delta.square().mean().sqrt().item()}


SNAPSHOT_LIMITS = {"MARE": 5.0, "MERE": 1.5, "RMSE": 1.5}


def check_snapshot(actual, golden):
    """Return metrics and the inclusive per-snapshot CPU comparison verdict."""
    metrics = snapshot_metrics(actual, golden)
    return metrics, all(metrics[name] <= limit for name, limit in SNAPSHOT_LIMITS.items())
