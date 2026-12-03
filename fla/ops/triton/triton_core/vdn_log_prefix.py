# SPDX-License-Identifier: BSD-3-Clause
"""Deterministic FP32 frame prefixes for the VDN bridge."""
import torch
import triton
import triton.language as tl


@triton.jit
def _local_prefix(logs, prefix, frames, channels, groups, tiles, BLOCK: tl.constexpr):
    job = tl.program_id(0)
    group = job // tiles
    col = job % tiles * BLOCK + tl.arange(0, BLOCK)
    valid = col < channels
    width = frames // groups
    extra = frames % groups
    first = group * width + tl.minimum(group, extra)
    end = first + width + (group < extra).to(tl.int32)
    total = tl.full((BLOCK,), 0, tl.float32)
    if group == 0:
        tl.store(prefix + col, total, valid)
    for row in range(first, end):
        total = total + tl.load(logs + row * channels + col, valid, other=0)
        tl.store(prefix + (row + 1) * channels + col, total, valid)
    # The caller owns this temporary. The next kernel consumes the group totals.
    tl.store(logs + first * channels + col, total, valid)


@triton.jit
def _offset_prefix(logs, prefix, frames, channels, groups, tiles, BLOCK: tl.constexpr):
    job = tl.program_id(0)
    group = 1 + job // tiles
    col = job % tiles * BLOCK + tl.arange(0, BLOCK)
    valid = col < channels
    width = frames // groups
    extra = frames % groups
    offset = tl.full((BLOCK,), 0, tl.float32)
    for prior in range(group):
        first = prior * width + tl.minimum(prior, extra)
        offset = offset + tl.load(logs + first * channels + col, valid, other=0)
    first = group * width + tl.minimum(group, extra)
    end = first + width + (group < extra).to(tl.int32)
    for row in range(first, end):
        addr = prefix + (row + 1) * channels + col
        tl.store(addr, offset + tl.load(addr, valid, other=0), valid)


def log_prefix(logs):
    """Consume contiguous FP32 [F,H,D] scratch and return [F+1,H,D]."""
    frames, heads, dim = logs.shape
    channels = heads * dim
    block = 128
    tiles = triton.cdiv(channels, block)
    vectors = triton.runtime.driver.active.utils.get_device_properties(logs.device)["num_vectorcore"]
    groups = min(frames, vectors)
    prefix = logs.new_empty((frames + 1, heads, dim))
    stream = torch.npu.current_stream(logs.device).npu_stream
    _local_prefix[(groups * tiles,)](logs, prefix, frames, channels, groups, tiles,
                                    block, stream=stream)
    if groups > 1:
        _offset_prefix[((groups - 1) * tiles,)](logs, prefix, frames, channels, groups, tiles,
                                                block, stream=stream)
    return prefix
