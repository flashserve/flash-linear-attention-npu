# SPDX-License-Identifier: BSD-3-Clause
"""Host encoders for the SHMEM KCP session and continuous CP batch descriptors."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from operator import index


KCP_EXCHANGE_NONE = 0
KCP_EXCHANGE_ALL_GATHER = 1
KCP_FORWARD_WINDOW_HEADER = 5
KCP_FORWARD_MODES = {
    "all_gather_em": KCP_EXCHANGE_ALL_GATHER,
    "ptp_scan_em": 2,
}
MAX_I32 = (1 << 31) - 1
MAX_I64 = (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class KcpBatchMetadata:
    global_cu_seqlens: tuple[int, ...]
    cu_seqlens: tuple[int, ...]
    rank: int
    pre_num_ranks: int
    post_num_ranks: int
    num_chunks: int
    exchange_mode: int

    @property
    def num_tokens(self):
        return self.cu_seqlens[-1]

    @property
    def num_segments(self):
        return len(self.cu_seqlens) - 1

    @property
    def is_first_rank(self):
        return self.pre_num_ranks == 0

    @property
    def is_last_rank(self):
        return self.post_num_ranks == 0

def global_boundary_offsets(cu_seqlens):
    """Read and validate packed boundaries already available on the host."""
    tolist = getattr(cu_seqlens, "tolist", None)
    try:
        values = tuple(cu_seqlens if tolist is None else tolist())
        if any(isinstance(value, bool) for value in values):
            raise TypeError("boolean offset")
        offsets = tuple(index(value) for value in values)
    except TypeError as exc:
        raise ValueError("cu_seqlens must be one-dimensional and integral") from exc
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] > MAX_I64 or any(
        left >= right for left, right in zip(offsets, offsets[1:])
    ):
        raise ValueError("cu_seqlens must start at 0 and be strictly increasing")
    return offsets


def build_contiguous_metadata(cu_seqlens, *, rank, world_size, partition_layout="contiguous"):
    """Build local metadata for one continuous part of nonempty packed sequences."""
    if partition_layout != "contiguous":
        raise NotImplementedError("KCP v1 only executes contiguous partitions")
    if not (0 < world_size <= MAX_I32 and 0 <= rank < world_size):
        raise ValueError("invalid CP rank or group")
    offsets = global_boundary_offsets(cu_seqlens)
    local_tokens, remainder = divmod(offsets[-1], world_size)
    if remainder or not 0 < local_tokens <= MAX_I32 - 13:
        raise ValueError("CP requires equal, nonempty slices with INT32 local boundaries")
    start = rank * local_tokens
    stop = start + local_tokens
    first = bisect_right(offsets, start) - 1
    last = bisect_left(offsets, stop) - 1
    local = (0, *(offset - start for offset in offsets[first + 1:last + 1]), local_tokens)
    total_chunks = sum((right - left + 31) // 32 for left, right in zip(local, local[1:]))
    sequence_ends = set(offsets[1:])
    has_remote_dependency = any(boundary * local_tokens not in sequence_ends for boundary in range(1, world_size))
    return KcpBatchMetadata(
        offsets, local, rank, rank - offsets[first] // local_tokens,
        (offsets[last + 1] - 1) // local_tokens - rank, total_chunks,
        KCP_EXCHANGE_ALL_GATHER if has_remote_dependency else KCP_EXCHANGE_NONE,
    )
