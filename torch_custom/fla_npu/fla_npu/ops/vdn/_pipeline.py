# SPDX-License-Identifier: BSD-3-Clause
"""VDN workspace planning and kernel launch for 20- and 24-cube Ascend 910B devices."""

import ctypes
import struct
from functools import lru_cache
from pathlib import Path

import torch

from ..ascendc import _stable
from ._newton import video_schedule

_PACKAGE = Path(__file__).resolve().parent
_LIBRARY = _PACKAGE / "libvdn_dynamic_device.so"
_HAS_KERNEL = _LIBRARY.is_file()


@lru_cache(maxsize=1)
def _dynamic_available():
    if not _HAS_KERNEL:
        return False
    try:
        _stable.load()
        library = ctypes.CDLL(str(_LIBRARY))
        return (
            hasattr(library, "vdn_dynamic_forward")
            and (_PACKAGE / "frontend.version").is_file()
            and hasattr(_stable._dispatcher(), "npu_vdn_pipeline_from_features_dynamic")
        )
    except (OSError, RuntimeError):
        return False


@lru_cache(maxsize=32)
def _core_counts(device):
    props = torch.npu.get_device_properties(device)
    return (getattr(props, "cube_core_num", 0), getattr(props, "vector_core_num", 0))


@lru_cache(maxsize=1)
def _gather_offsets():
    # Byte offsets for spatial diagonal expansion, temporal weights and
    # the [32 tokens,16 groups,16 lanes] -> [16,32,16] transpose.
    indices = [
        2 * (lane * 25 + tap) if lane == other else 800
        for tap in range(25)
        for lane in range(16)
        for other in range(16)
    ]
    indices += [2 * (lane * 5 + tap) for tap in range(5) for lane in range(16)]
    indices += [2 * ((row * 16 + group) * 16 + lane) for group in range(16) for row in range(32) for lane in range(16)]
    return struct.pack(f"<{len(indices)}I", *indices)


@lru_cache(maxsize=32)
def _conv_table(device, frames, heads, cores, stream_key, grid):
    height, width = grid
    channels = heads * 128
    # Balance M tiles within a double-buffered 64 KiB L0C.
    blocks = (height * width + 15) // 16
    limit = (64 * 1024) // (2 * 16 * 16 * 4)
    tiles = (blocks + limit - 1) // limit
    m = (blocks + tiles - 1) // tiles
    # The convolution ABI uses a 256-byte tiling record followed by gather indices.
    raw = bytearray(256) + _gather_offsets()
    struct.pack_into(
        "<50i",
        raw,
        0,
        frames,
        channels,
        height,
        width,
        channels,
        5,
        5,
        channels // 16,
        1,
        1,
        height,
        width,
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        0,
        0,
        0,
        cores // 4,
        1,
        1,
        4,
        0,
        0,
        1,
        1,
        m,
        1,
        tiles,
        1,
        25,
        1,
        1,
        25,
        channels,
        16,
        1,
        0,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
    )
    return torch.frombuffer(raw, dtype=torch.uint8).to(device)


@lru_cache(maxsize=32)
def _whole_gram(device, stream, frames, tile, heads, tokens, cores, fp):
    # One K tile if both full-width operands fit into L1. Otherwise
    # use the native K partition supplied by the SoC tiler.
    k0, k_l0, size, key = (8, 1, 4, 65665) if fp else (16, 2, 2, 98433)
    k = (tokens + k0 - 1) // k0
    aligned = (tokens + 15) // 16 * 16
    tail = (frames - 1) % tile + 1
    if 2 * 128 * aligned * size > 512 * 1024 or k % k_l0 or tail * heads < cores:
        return None
    # The last word selects the FP32 or BF16 native batched product.
    raw = bytearray(512)
    for base, batch in ((0, tile * heads), (256, tail * heads)):
        per_core = (batch + cores - 1) // cores
        struct.pack_into(
            "<50i",
            raw,
            base,
            tokens,
            128,
            128,
            k,
            8,
            8,
            batch,
            1,
            1,
            1,
            batch,
            1,
            1,
            1,
            batch,
            1,
            1,
            1,
            batch,
            per_core,
            1,
            1,
            cores,
            1,
            1,
            1,
            1,
            1,
            1,
            8,
            k_l0,
            8,
            k // k_l0,
            k // k_l0,
            1,
            1,
            k,
            k,
            1,
            per_core,
            1,
            1,
            2 if fp else 1,
            0,
            0,
            int(not fp),
            0,
            0,
            1,
            14,
        )
        struct.pack_into("<i", raw, base + 252, key)
    return torch.frombuffer(raw, dtype=torch.uint8).to(device)


@lru_cache(maxsize=16)
def _empty_gram(device, stream):
    return torch.zeros(512, dtype=torch.uint8, device="cpu").to(device)


def _matches(tensor, device, dtype, shape):
    return (
        tensor.device == device
        and tensor.dtype == dtype
        and tensor.shape == shape
        and tensor.is_contiguous()
        and tensor.data_ptr() % 32 == 0
        and not tensor.is_neg()
        and not tensor.is_conj()
    )


def _panel_size(q, requested, conv):
    frames, heads, tokens, dim = q.shape
    stride = heads * tokens * dim
    available = (2**31 - 1) // stride
    if available < frames and conv:
        available -= 4
    if available < 1:
        raise ValueError("VDN feature tile with its convolution halo exceeds 32-bit element indexing")
    # Budget one BF16 feature at 512 MiB and one matrix bank at 128 MiB.
    capacity = max(1, min((512 << 20) // (2 * stride), (128 << 20) // (4 * heads * dim * dim)))
    maximum = min(available, capacity, requested or frames)
    panels = (frames + maximum - 1) // maximum
    return (frames + panels - 1) // panels


def forward(q, k, v, beta, alpha, bounds, text_state, *, short_conv, frame_size, frame_tile, frontend, grams):
    frames, heads, tokens, dim = q.shape
    device, bf = q.device, torch.bfloat16
    if not all(
        x.ndim == 4 and _matches(x.transpose(1, 2), device, bf, (frames, tokens, heads, dim)) for x in (q, k, v)
    ):
        raise ValueError("Q/K/V must be aligned BF16 views of contiguous [F,S,H,128] on the video device")
    if not _matches(beta, device, bf, (frames, heads, tokens)):
        raise ValueError("beta must be aligned contiguous BF16 [F,H,S] on the video device")
    if bounds.shape != (frames, 2) or bounds.device.type != "cpu" or bounds.dtype != torch.int64:
        raise ValueError("bounds must be CPU int64 [F,2]")

    weights = short_conv or {}
    if frame_size is not None:
        grid = tuple(frame_size)
        if len(grid) != 2 or any(type(axis) is not int or axis < 1 for axis in grid) or grid[0] * grid[1] != tokens:
            raise ValueError("frame_size must be a positive (height, width) pair with height*width=S")
    if weights:
        if set(weights) != {"k", "v"} or frame_size is None:
            raise ValueError("short_conv requires K and V weights and frame_size=(height, width)")
        for pair in weights.values():
            if (
                len(pair) != 2
                or not _matches(pair[0], device, bf, (heads * dim, 1, 5, 5))
                or not _matches(pair[1], device, bf, (heads * dim, 5))
            ):
                raise ValueError("short_conv requires aligned contiguous BF16 [H*128,1,5,5] and [H*128,5] weights")

    else:
        grid = (1, tokens)

    import torch_npu

    tensors = [q, k, v, beta, *(w for pair in weights.values() for w in pair)]
    if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
        raise ValueError("VDN video inputs and convolution weights require base NPU format (0 or 2)")
    cores, vectors = _core_counts(device)
    if cores not in (20, 24) or vectors != 2 * cores:
        raise RuntimeError("VDN requires a 20/40 or 24/48 AIC/AIV configuration")

    if not _dynamic_available():
        raise RuntimeError("the dynamic VDN frontend payload is required")
    return _launch(q, k, v, beta, alpha, bounds, text_state, weights, frame_tile, cores, grid, frontend, grams)


def _launch(q, k, v, beta, alpha, bounds, text_state, weights, tile, cores, frame_size, frontend, grams):
    f, h, s, d = q.shape
    valid = all(0 <= lo <= i <= hi < f for i, (lo, hi) in enumerate(bounds.tolist()))
    if not valid:
        raise ValueError("bounds must satisfy 0 <= lo <= frame <= hi < F")

    def bf(*shape):
        return torch.empty(shape, device=q.device, dtype=torch.bfloat16)

    def fp(*shape):
        return torch.empty(shape, device=q.device, dtype=torch.float32)

    def matrix():
        return fp(f, h, d, d)

    # Allocate and reuse each cached table on the same stream, including across LRU evictions.
    stream = _stable._current_stream_ptr()
    tables = [_conv_table(q.device, f, h, cores, stream, frame_size)]
    for fp32, native in zip((True, False), grams):
        table = _whole_gram(q.device, stream, f, tile, h, s, cores, fp32)
        if table is None:
            table = native if native.numel() else _empty_gram(q.device, stream)
        tables.append(table)
    inputs = [
        q,
        k,
        v,
        beta,
        alpha,
        bounds.contiguous().to(q.device),
        text_state if text_state is not None else q,
        *weights.get("k", (q, q)),
        *weights.get("v", (q, q)),
        *tables,
    ]
    width, length = frontend[11:13]
    volume = max(tile * h * s * d, length * d)
    key_volume = max(volume, (f + d) * width + h * d * d + h * d + h + 40)
    planes = min(f, tile + 4) * h * s * d if weights else 0
    filt = h * 8 * 25 * 16 * 16 if weights else 0
    time_weights = 5 * h * d if weights else 0
    block = tile * h * d * d
    workspace = [
        bf(max(planes, length * h)),
        bf(filt),
        bf(planes),
        bf(planes),
        bf(time_weights),
        bf(time_weights),
        bf(volume),
        bf(volume),
        bf(max(volume, planes)),
        fp(key_volume),
        fp(volume),
        fp(block),
        bf(block),
        fp(max(block, filt // 2)),
        fp(block),
        fp(block),
        fp(block),
        fp(d, d),
        fp(d, d),
        fp(cores * 6 * d * d),
        matrix(),
        fp(f + 1, h, d, d),
        fp(f + 1, h, d, d),
        fp(3, f, h, d),
        fp(f + 1, h, d),
        bf(block),
        bf(f, h, s, d),
    ]
    _stable._op("npu_vdn_pipeline_from_features_dynamic")(
        *inputs,
        *workspace,
        *frame_size,
        tile,
        video_schedule(s)[1] - 1,
        bool(weights),
        text_state is not None,
        stream,
        cores,
        *frontend,
    )
    return workspace[-1]
