"""Manually scheduled VDN kernel for 20- and 24-cube Ascend 910B devices."""
import ctypes
from functools import lru_cache
from pathlib import Path
import struct

import torch

from ._newton import ITERATIONS, video_schedule
from ..ascendc import _stable


_PACKAGE = Path(__file__).resolve().parent
_LIBRARY = _PACKAGE / "libvdn_pipeline_device.so"
_HAS_KERNEL = _LIBRARY.is_file()


@lru_cache(maxsize=2)
def _dynamic_available(from_features):
    name = "npu_vdn_pipeline_from_features_dynamic" if from_features else "npu_vdn_pipeline_dynamic"
    if not _HAS_KERNEL:
        return False
    try:
        _stable.load()
        library = ctypes.CDLL(str(_PACKAGE/"libvdn_dynamic_device.so"))
        return (hasattr(library, "vdn_dynamic_forward")
                and (not from_features or (_PACKAGE/"manual_tiling"/"frontend.version").is_file())
                and hasattr(_stable._dispatcher(), name))
    except (OSError, RuntimeError):
        return False


@lru_cache(maxsize=32)
def _core_counts(device):
    props = torch.npu.get_device_properties(device)
    return (getattr(props, "cube_core_num", 0), getattr(props, "vector_core_num", 0))


@lru_cache(maxsize=16)
def _tiling(device, frames, heads, cores, stream_key=None, frame_size=(27, 15)):
    tables = []
    batch = frames * heads
    channels = heads * 128
    per_core = (batch + cores - 1) // cores
    for name in ("c", "a", "b"):
        # All supported shapes share the layout, tile dimensions and lookup tables.
        raw = bytearray((_PACKAGE / "manual_tiling" / f"{name}-85-7.bin").read_bytes())
        if name == "c":
            # Batch, input/output channels, packed groups, batch grid and logical groups.
            height, width = frame_size
            fields = ((0, frames), (4, channels), (8, height), (12, width),
                      (16, channels), (28, channels // 16), (40, height), (44, width),
                      (92, cores // 4), (156, channels))
        else:
            # Flat batch, A/B/C batch strides, matrices per core and L1 batch tile.
            fields = ((24, batch), (40, batch), (56, batch), (72, batch),
                      (76, per_core), (88, cores), (156, per_core))
        for offset, value in fields:
            struct.pack_into("<i", raw, offset, value)
        tables.append(torch.frombuffer(raw, dtype=torch.uint8).to(device))
    return tuple(tables)


@lru_cache(maxsize=64)
def _small_gram_table(actual, padded, tokens, soc):
    import json
    import subprocess
    import sys
    worker = Path(__file__).with_name("_frontend_tiling.py")
    result = subprocess.run([sys.executable, str(worker), str(padded), str(actual),
                             "0", str(tokens), soc, "gram"], capture_output=True, text=True)
    if result.returncode:
        return None
    return json.loads(result.stdout.strip().splitlines()[-1])


@lru_cache(maxsize=16)
def _small_gram_device_table(device, stream, frames, tile, heads, tokens, cores):
    # Mixed matrix/core ownership in a small final batch can change the native
    # FP32 K accumulation order; match the installed native Gram schedule.
    tail = (frames - 1) % tile + 1
    actual = tail * heads
    if actual < cores:
        from .frontend import _device_soc
        soc = _device_soc(device)
        if soc is not None:
            padded = (1 << (tail-1).bit_length()) * heads
            raw = _small_gram_table(actual, padded, tokens, soc)
            if raw:
                return torch.frombuffer(bytearray.fromhex(raw),dtype=torch.uint8).to(device)
    return torch.empty(0, device=device, dtype=torch.uint8)


def _matches(tensor, device, dtype, shape):
    return (tensor.device == device and tensor.dtype == dtype and tensor.shape == shape
            and tensor.is_contiguous() and tensor.data_ptr() % 32 == 0
            and not tensor.is_neg() and not tensor.is_conj())


def try_forward(q, k, v, beta, alpha, bounds, text_state, *, delta_rule, fuse_silu,
                fuse_qk_l2norm, short_conv, frame_size, frame_tile, pad_tail, value_first, frontend=None):
    frames, heads, tokens, dim = q.shape
    if (not _HAS_KERNEL or not (1 <= frames <= 1024 and 1 <= heads <= 64) or tokens < 1 or dim != 128
            or delta_rule != "newton_schulz" or not (fuse_silu and fuse_qk_l2norm and pad_tail)
            or frame_tile < 1 or frame_tile & (frame_tile - 1)
            or not torch.are_deterministic_algorithms_enabled() or torch.npu.matmul.allow_hf32
            or torch.npu.conv.allow_hf32 or torch.npu.is_current_stream_capturing()
            or "910B" not in torch.npu.get_device_name(q.device)):
        return None
    device, bf = q.device, torch.bfloat16
    if not all(x.ndim == 4 and _matches(x.transpose(1, 2), device, bf, (frames,tokens,heads,dim))
               for x in (q, k, v)):
        return None
    if (not _matches(beta, device, bf, (frames, heads, tokens))
            or not _matches(alpha, device, torch.float32, (frames, heads, dim))
            or bounds.shape != (frames, 2) or bounds.device.type != "cpu" or bounds.dtype != torch.int64
            or (text_state is not None and not _matches(text_state, device, torch.float32, (heads, dim, dim)))):
        return None

    weights = short_conv or {}
    grid = tuple(frame_size or ()) if weights else (1, tokens)
    if weights:
        if set(weights) != {"k", "v"} or len(grid) != 2 or min(grid) < 1 or grid[0] * grid[1] != tokens:
            return None
        for pair in weights.values():
            if (len(pair) != 2 or not _matches(pair[0], device, bf, (heads*dim, 1, 5, 5))
                    or not _matches(pair[1], device, bf, (heads*dim, 5))):
                return None
    tensors = [q,k,v,beta,alpha,*(w for pair in weights.values() for w in pair)]
    if text_state is not None:
        tensors.append(text_state)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return None
    # The device code directly consumes base-format, physically contiguous storage.
    import torch_npu
    if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
        return None
    cores, vectors = _core_counts(q.device)
    if cores not in (20, 24) or vectors != 2 * cores:
        return None
    # A small final bmm can tile Gram A along M/K differently from the full batch.
    # Use the reference frame plan's padded batch size to preserve its FP32 sum order.
    tail = (frames - 1) % frame_tile + 1
    padded_tail = 1 << (tail - 1).bit_length()
    legacy = (64 <= frames <= 96 and 4 <= heads <= 16 and tokens == 405
              and frame_tile in (32, 64) and frame_tile * heads <= 512 and padded_tail * heads >= cores
              and (not weights or grid in ((27, 15), (15, 27)))
              and (frontend is None or frontend[8].numel() > 0))
    if legacy:
        return _launch(q,k,v,beta,alpha,bounds,text_state,weights,frame_tile,cores,
                       grid if weights else (27,15),frontend)
    if not _dynamic_available(frontend is not None):
        return None

    from .forward import _default_frame_tile
    panel = min(frames, frame_tile, _default_frame_tile(q, "newton_schulz"))
    addressable = (2**31 - 1) // (heads * tokens * dim)
    if addressable < frames:
        panel = min(panel, addressable - (4 if weights else 0))
    if panel < 1:
        return None
    if frontend is not None and frontend[8].numel():
        # Native frontend tables target the legacy device implementation.
        empty = torch.empty(0, device=device, dtype=torch.uint8)
        frontend = (*frontend[:8], empty, empty, empty, *frontend[11:])
    return _launch(q,k,v,beta,alpha,bounds,text_state,weights,panel,cores,grid,frontend,dynamic=True)


def _launch(q, k, v, beta, alpha, bounds, text_state, weights, tile, cores, frame_size, frontend=None,
            dynamic=False):
    f, h, s, d = q.shape
    if f <= 96:
        # For a short CPU window table, validate without dispatching six tensor operations.
        valid = all(0 <= lo <= i <= hi < f for i, (lo, hi) in enumerate(bounds.tolist()))
    else:
        row = torch.arange(f, device="cpu")
        lo, hi = bounds.unbind(1)
        valid = ((lo >= 0) & (lo <= row) & (row <= hi) & (hi < f)).all()
    if not valid:
        raise ValueError("bounds must satisfy 0 <= lo <= frame <= hi < F")
    def bf(*shape):
        return torch.empty(shape, device=q.device, dtype=torch.bfloat16)
    def fp(*shape):
        return torch.empty(shape, device=q.device, dtype=torch.float32)
    def matrix():
        return fp(f,h,d,d)
    # Allocate and reuse each cached table on the same stream, including across LRU evictions.
    stream = _stable._current_stream_ptr()
    if dynamic:
        empty = torch.empty(0, device=q.device, dtype=torch.uint8)
        tables = (empty, _small_gram_device_table(q.device, stream, f, tile, h, s, cores), empty)
    else:
        tables = _tiling(q.device, f, h, cores, stream, frame_size)
    inputs = [q,k,v,beta,alpha,bounds.contiguous().to(q.device),text_state if text_state is not None else q,
              *weights.get("k",(q,q)),*weights.get("v",(q,q)),*tables]
    op = "npu_vdn_pipeline_from_features" if frontend is not None else "npu_vdn_pipeline"
    if dynamic:
        length = frontend[12] if frontend is not None else 0
        volume = max(tile*h*s*d, length*d)
        key_volume = volume
        if frontend is not None:
            width = frontend[11]
            key_volume = max(volume, (f + d)*width + h*d*d + h*d + h + 40)
        planes = min(f, tile + 4)*h*s*d if weights else 0
        time_weights = 5*h*d if weights else 0
        block_matrices = (tile,h,d,d)
        workspace = [
            bf(length), bf(0), bf(0), bf(planes), bf(time_weights), bf(time_weights),
            bf(volume), bf(volume), bf(volume), fp(key_volume), fp(volume),
            fp(*block_matrices), bf(*block_matrices), fp(*block_matrices),
            fp(*block_matrices), fp(*block_matrices), fp(*block_matrices),
            fp(d,d), fp(d,d), fp(cores*6*d*d), matrix(), fp(0),
            fp(f+1,h,d,d), fp(f+1,h,d,d), fp(3,f,h,d), fp(f+1,h,d),
            bf(*block_matrices), bf(f,h,s,d),
        ]
        _stable._op(op + "_dynamic")(*inputs, *workspace, *frame_size, tile, video_schedule(s)[1]-1,
                                    bool(weights), text_state is not None, stream, cores,
                                    *(frontend or ()))
        return workspace[-1]
    if weights:
        spatial_shape = (f*h*s*d,)  # flat GM storage for the packed 5HD panel
        workspace = [bf(*spatial_shape),bf(h*8,25,16,16),bf(*spatial_shape),bf(f,h,s,d),bf(5,h*d),bf(5,h*d)]
    else:
        workspace = [bf(0)] * 6
    # Buffer ordering is shared with the checked C++ binding in params.hpp.
    workspace.extend([
        bf(f,h,s,d),bf(f,h,s,d),bf(f,h,s,d),fp(f,h,s,d),fp(f,h,s,d),
        matrix(),bf(f,h,d,d),matrix(),matrix(),matrix(),matrix(),
        fp(d,d),fp(d,d),fp(cores*6*d*d),matrix(),fp(0),
        fp(f+1,h,d,d),fp(f+1,h,d,d),fp(3,f,h,d),fp(f+1,h,d),bf(f,h,d,d),bf(f,h,s,d),
    ])
    groups = 4 if h <= 8 else 2
    panel = 4 * ((f + 2 * groups) // (4 * groups))
    _stable._op(op)(*inputs, *workspace, f, h, panel, ITERATIONS - 1,
                    bool(weights), text_state is not None, stream, cores, *(frontend or ()))
    return workspace[-1]
