"""Stride regression cases shared by the public-API smoke test and ATK."""

import torch


def make_view(values, steps, offset, device, transpose=False):
    """Create a logical view on a sentinel-filled backing, preserving its physical layout on NPU."""
    shape = values.shape
    padded = [max(1, n) * step for n, step in zip(shape, steps)]
    order = list(range(len(shape)))
    if transpose:
        order[-1], order[-2] = order[-2], order[-1]
    pitch, size = [0] * len(shape), 1
    for axis in reversed(order):
        pitch[axis] = size * steps[axis]
        size *= padded[axis]
    backing = torch.full((size + offset + 7,), 71, dtype=values.dtype)
    backing.as_strided(shape, pitch, offset).copy_(values)
    npu = backing.to(device)
    return npu.as_strided(shape, pitch, offset), backing, npu


def prepare_case(spec, device, reference, *, reset_on_reuse=False):
    from reference import replay_layer

    mode = spec.get("mode", 15 if spec.get("bf16") else 0)
    layout = spec["layout"]
    active = spec.get("strided", "all")
    strided = lambda name: active in ("all", name)
    layers, blocks = spec.get("layers", 2), 4
    heads, key_heads = spec.get("value_heads", 2), spec.get("key_heads", 2)
    steps, channels, history = spec.get("tokens", 3), 3, spec.get("history", 8)
    gen = torch.Generator().manual_seed(74)
    def values(shape, bit):
        dtype = torch.bfloat16 if mode & bit else torch.float32
        return torch.randint(-4, 5, shape, generator=gen).to(dtype) / 8

    state, corr, conv, saved, logical = [], [], [], [], []
    for d in range(layers):
        initial = values((blocks, heads, 128, 128), 1)
        correction = values((blocks, heads, steps, 128), 2)
        history_values = values((blocks, channels, history), 8)
        if layout == "pwc":
            history_values = history_values.transpose(1, 2).contiguous()
        st, st_cpu, st_dev = make_view(initial, (2, 1, 1, d + 1) if strided("state") else (1,)*4,
                                       1, device, strided("state") and d == 1)
        cv, cv_cpu, cv_dev = make_view(history_values, (2, 2, d + 2) if strided("conv") else (1,)*3,
                                       3, device)
        ct, _, _ = make_view(correction, (2, 1, 2, d + 2) if strided("correction") else (1,)*4,
                             2, device)
        if spec.get("broadcast"):
            ct = ct[..., :1].expand_as(ct)
            correction = correction[..., :1].expand_as(correction)
        state.append(st)
        conv.append(cv)
        corr.append(ct)
        saved.append((st_cpu, st_dev, cv_cpu, cv_dev))
        logical.append((initial, history_values, correction))

    shape = (layers, blocks, key_heads, steps, 128)
    key = values(shape, 4)
    gate = torch.where(values(shape, 4) < 0, -128.0, 0.0).to(key.dtype)
    # g starts K elements after k. Column stride 3 interleaves the two vectors without overlap.
    width = 576 if strided("kg") else 256
    token_count = max(1, steps)
    pitch = (blocks*key_heads*token_count*width, key_heads*token_count*width, token_count*width,
             width, 3 if strided("kg") else 1)
    packed = torch.full((layers*pitch[0]+137,), 71, dtype=key.dtype)
    gate_pitch = (pitch[1], layers * pitch[1], *pitch[2:]) if strided("kg") else pitch
    for value, strides, offset in ((key, pitch, 2), (gate, gate_pitch, 130)):
        packed.as_strided(shape, strides, offset).copy_(value)
    cache = packed.to(device)
    k = cache.as_strided(shape, pitch, 2)
    g = cache.as_strided(shape, gate_pitch, 130)
    columns = ([1, 3], [min(2, steps), steps], [1, 3], [-1, 2], [0, min(1, steps)])
    if spec.get("broadcast"):
        k = k[..., :1].expand_as(k)
        g = g[..., :1].expand_as(g)
        key = key[..., :1].expand_as(key)
        gate = gate[..., :1].expand_as(gate)
    if spec.get("broadcast") or spec.get("omit_boundary"):
        columns = (*columns[:3], [-1, -1], [0, 0])
    requests = list(zip(*columns))
    meta = [make_view(torch.tensor(col, dtype=torch.int32), (i + 2 if strided(str(i)) else 1,),
                      i + 1, device)[0] for i, col in enumerate(columns)]
    if spec.get("broadcast"):
        meta[3:] = [item[:1].expand(2) for item in meta[3:]]
    if not reference:
        from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused
        originals = [(dst, src.to(device)) for a, b, c, d in saved for src, dst in ((a, b), (c, d))] if reset_on_reuse else []
        used = False

        def launch():
            nonlocal used
            if used:
                for backing, original in originals:
                    backing.copy_(original)
            used = True
            request_args = meta[:3] if spec.get("omit_boundary") else meta
            kda_recoverssm_commit_compact_fused(state, conv, corr, k, g, *request_args, conv_state_layout=layout.upper())
            return tuple(storage for _, state_storage, _, conv_storage in saved for storage in (state_storage, conv_storage))
        return launch
    outputs = []
    for d, (st_cpu, st_dev, cv_cpu, cv_dev) in enumerate(saved):
        initial, history_values, correction = logical[d]
        expected = replay_layer(initial, history_values, correction, torch.stack((key[d], gate[d]), -2),
                                requests, layout, fused_fp32=spec.get("fused_fp32", False))
        for backing, view, result in zip((st_cpu, cv_cpu), (state[d], conv[d]), expected):
            backing.as_strided(view.shape, view.stride(), view.storage_offset()).copy_(result)
        outputs.extend((st_cpu, cv_cpu))
    return lambda: tuple(outputs)


def run_case(spec, device, reference):
    return prepare_case(spec, device, reference)()
