"""Deterministic TensorList fixtures and CPU comparisons for RecoverSSM ATK."""

import math

import torch

from reference import check_snapshot


def make_inputs(device, dtype, slots, aligned, conv_dtype, *, layout=None, strided=True, seed=1729,
                layers=2, value_heads=4, key_heads=2, channels=3, history_extra=2):
    # All values originate on CPU. Transfer the backing tensors before making
    # views so that both devices see the same offsets, strides and padding.
    generator = torch.Generator().manual_seed(seed)
    pages = [[] for _ in range(5)]
    backing = [[] for _ in pages]

    def allocate(shape, kind):
        return torch.rand(shape, generator=generator).to(dtype=kind).to(device)

    for layer in range(layers):
        blocks, records = 8, 6
        history = slots + history_extra
        offset = 1 + layer % 2
        if layout == "PWC" or (layout is None and aligned):
            conv = allocate((blocks, history, channels + 2), conv_dtype)
            conv_view = conv[:, :, offset:offset + channels].transpose(1, 2)
        else:
            conv = allocate((blocks, channels, history + 2), conv_dtype)
            conv_view = conv[:, :, offset:offset + history]
        # Every committed window from block 6 includes three distinct 16-bit payloads.
        # One payload is NaN in both formats. A floating-point conversion could change its bits.
        for channel, payload in enumerate((-32768, 1, 0x7FC1)[:channels]):
            time = max(0, slots - 1) if channel < 2 else max(0, min(9, slots) - 1)
            conv_view[6, channel, time:time + 1].view(torch.int16).fill_(payload)
        state = allocate((blocks, value_heads, 128, 258), dtype)
        corr = allocate((records, value_heads, slots, 258), torch.float32)
        key = allocate((records, key_heads, slots, 258), torch.bfloat16)
        decay = allocate((records, key_heads, slots, 130), torch.bfloat16)
        stepped = slice(offset, offset + 256, 2)
        views = (conv_view, state[..., stepped], corr[..., stepped],
                 key[..., stepped], decay[..., offset:offset + 128])
        if not strided:
            if conv_view.stride(1) == 1:
                conv = conv_view.transpose(1, 2).contiguous()
                conv_view = conv.transpose(1, 2)
            else:
                conv = conv_view.contiguous()
                conv_view = conv
            state, corr, key, decay = (page.contiguous() for page in views[1:])
            views = (conv_view, state, corr, key, decay)
        for group, owners, view, owner in zip(pages, backing, views, (conv, state, corr, key, decay)):
            group.append(view)
            owners.append(owner)

    def vector(values):
        owner = torch.full((2 * len(values),), -99, dtype=torch.int32)
        owner[1::2] = torch.tensor(values, dtype=torch.int32)
        return owner.to(device)[1::2]

    # Rows cover a boundary on the source page, L=T on the final page,
    # an ordinary in-place write, an empty row and a nonnegative sentinel.
    lengths = [slots, min(2, slots), min(1, slots), 0, min(1, slots)]
    plan = [vector([6, 2, 4, 7, 0]), vector(lengths), vector([7, 3, 4, 2, 1])]
    if aligned:
        plan.extend((vector([0, 0, lengths[2], 0, lengths[4]]),
                     vector([lengths[0], lengths[1], 0, 0, 0]),
                     vector([6, 3, 0, 0, 0]),
                     vector([min(9, slots), lengths[1], 0, 0, 0])))
    written = set() if slots == 0 else ({3, 4, 6, 7} if aligned else {3, 4, 7})
    return pages, backing, plan, written


def bits(tensor):
    return tensor.contiguous().view(torch.uint8)


def freeze_case(dtype, slots, aligned, conv_dtype, **profile):
    pages, backing, plan, written = make_inputs("cpu", dtype, slots, aligned, conv_dtype,
                                                **profile)
    views = [[(tuple(page.shape), page.stride(), page.storage_offset()) for page in group] for group in pages]
    vectors = [(vec._base, tuple(vec.shape), vec.stride(), vec.storage_offset()) for vec in plan]
    return dict(dtype=str(dtype), conv_dtype=str(conv_dtype), slots=slots, aligned=aligned, owners=backing, views=views,
                plan=vectors, written=sorted(written))


def empty_nd(shape, dtype, device):
    # One-dimensional allocation keeps the NPU storage format ND for higher-rank views.
    return torch.empty(math.prod(shape), dtype=dtype, device=device).view(shape)


def restore(case, device):
    owners = [[page.flatten().to(device, copy=True).view(page.shape) for page in group]
              for group in case["owners"]]
    views = [[page.as_strided(*layout) for page, layout in zip(group, layouts)]
             for group, layouts in zip(owners, case["views"])]
    vectors = [base.to(device, copy=True).as_strided(shape, stride, offset)
               for base, shape, stride, offset in case["plan"]]
    return views, owners, vectors


def verify_case_outputs(case, cpu, expected, actual):
    written = case["written"]
    metrics = []
    for role, (owners, targets) in enumerate(zip(actual, expected)):
        for layer, (owner, target) in enumerate(zip(owners, targets)):
            got = owner.to(device="cpu", copy=True)
            if role == 1:
                # Compare written views separately. Every other byte, including
                # holes inside each written block, remains in the exact check.
                view = got.as_strided(*case["views"][role][layer])
                for block in sorted(written):
                    want = cpu[1][layer][block]
                    values, passed = check_snapshot(view[block], want)
                    metrics.append(dict(layer=layer, block=block, **values))
                    if not passed:
                        raise AssertionError(f"state[{layer}][{block}] {values}")
                    view[block].copy_(want)
            if not torch.equal(bits(got), bits(target)):
                raise AssertionError(f"exact storage mismatch for role {role}, layer {layer}")
    return metrics
