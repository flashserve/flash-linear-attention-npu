"""Device-side single-kernel static chunk index builder for NPU Graph mode."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_chunk_indices_static_kernel(
    cu_seqlens,
    cu_stride,
    chunk_indices,
    chunk_offsets,
    N: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    NT_MAX: tl.constexpr,
):
    acc = 0
    tl.store(chunk_offsets + 0, acc)
    for i_n in range(N):
        bos = tl.load(cu_seqlens + i_n * cu_stride).to(tl.int32)
        eos = tl.load(cu_seqlens + (i_n + 1) * cu_stride).to(tl.int32)
        length = eos - bos
        n_chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        for i_t in range(n_chunks):
            slot = acc + i_t
            if slot < NT_MAX:
                tl.store(chunk_indices + slot * 2, i_n)
                tl.store(chunk_indices + slot * 2 + 1, i_t)
        acc = acc + n_chunks
        tl.store(chunk_offsets + i_n + 1, acc)
    for slot in range(acc, NT_MAX):
        tl.store(chunk_indices + slot * 2, -1)
        tl.store(chunk_indices + slot * 2 + 1, 0)


def prepare_chunk_indices_static_fast(
    cu_seqlens: torch.Tensor,
    chunk_size: int,
    nt_max: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fixed-capacity chunk indices and offsets on the current NPU stream.

    Pass nondecreasing int32 or int64 sequence offsets starting at zero.
    Offsets and counts must fit in int32. The caller supplies enough slots
    for all chunks across all sequences on every replay. Unused rows contain
    (-1, 0). Both outputs retain the input dtype and device.
    """
    # Only inspect metadata here. Reading device values would break graph capture.
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() == 0:
        raise ValueError("cu_seqlens must be a nonempty 1D tensor")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise TypeError("cu_seqlens must have dtype int32 or int64")
    if chunk_size <= 0 or nt_max < 0:
        raise ValueError("chunk_size must be positive and nt_max must be nonnegative")
    n_seqs = int(cu_seqlens.shape[0]) - 1
    cu_stride = int(cu_seqlens.stride(0))
    chunk_indices = torch.empty((nt_max, 2), dtype=cu_seqlens.dtype, device=cu_seqlens.device)
    chunk_offsets = torch.empty((n_seqs + 1,), dtype=cu_seqlens.dtype, device=cu_seqlens.device)
    _prepare_chunk_indices_static_kernel[(1,)](
        cu_seqlens=cu_seqlens,
        cu_stride=cu_stride,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        N=n_seqs,
        CHUNK_SIZE=int(chunk_size),
        NT_MAX=int(nt_max),
    )
    return chunk_indices, chunk_offsets
