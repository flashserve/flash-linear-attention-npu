# SPDX-License-Identifier: BSD-3-Clause
"""Host encoders for the SHMEM KCP session and continuous CP batch descriptors."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from operator import index
import sys


KCP_EXCHANGE_NONE = 0
KCP_EXCHANGE_ALL_GATHER = 1
MAX_I32 = (1 << 31) - 1
MAX_I64 = (1 << 63) - 1


@dataclass(frozen=True, **({"slots": True} if sys.version_info >= (3, 10) else {}))
class KcpBatchMetadata:
    global_cu_seqlens: tuple[int, ...]
    cu_seqlens: tuple[int, ...]
    rank: int
    pre_num_ranks: int
    post_num_ranks: int
    num_chunks: int
    exchange_mode: int
    span_all_ranks_tolerant: bool
    global_seq_start: int  # Includes a leading continuation, if any.
    part_pre: tuple = ()
    part_post: tuple = ()
    local_ids: tuple = ()
    local_final: tuple = ()
    front_count: int = 0

    @property
    def local_seg_seq_ids(self) -> tuple[int, ...]:
        """Global request IDs in final_state row order, including continuations."""
        if self.local_ids:
            return self.local_ids
        return tuple(range(self.global_seq_start, self.global_seq_start + self.num_segments))

    @property
    def local_seg_is_final(self) -> tuple[bool, ...]:
        if self.local_ids:
            return self.local_final
        return tuple(i + 1 < self.num_segments or self.is_last_rank for i in range(self.num_segments))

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


def compute_max_node_span(offsets, local_tokens, local_world):
    """Compute max cross-node document span S = max_doc(floor((b-1)/L_node) - floor(a/L_node) + 1)."""
    if local_tokens <= 0 or local_world <= 0:
        return 1
    node_tokens = local_tokens * local_world
    max_span = 1
    for left, right in zip(offsets, offsets[1:]):
        span = (right - 1) // node_tokens - left // node_tokens + 1
        if span > max_span:
            max_span = span
    return max_span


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
    total_chunks = sum((right - left + 63) // 64 for left, right in zip(local, local[1:]))
    sequence_ends = set(offsets[1:])
    has_remote_dependency = any(boundary * local_tokens not in sequence_ends for boundary in range(1, world_size))
    # The last sequence touching rank 0 must extend into the final rank.
    span_all_ranks_tolerant = offsets[bisect_left(offsets, local_tokens)] > offsets[-1] - local_tokens
    return KcpBatchMetadata(
        offsets, local, rank, rank - offsets[first] // local_tokens,
        (offsets[last + 1] - 1) // local_tokens - rank, total_chunks,
        KCP_EXCHANGE_ALL_GATHER if has_remote_dependency else KCP_EXCHANGE_NONE,
        span_all_ranks_tolerant, first,
    )


def build_zigzag_metadata(cu_seqlens, *, rank, world_size):
    """Concatenate two natural-order slices, keeping the split even at a local turn."""
    if not 2 <= world_size <= 128 or not 0 <= rank < world_size:
        raise ValueError("invalid Zigzag topology")
    edges = global_boundary_offsets(cu_seqlens)
    n = 2 * world_size
    width, rem = divmod(edges[-1], n)
    if rem or not 0 < width <= (MAX_I32 - 64) // 2:
        raise ValueError("Zigzag requires a positive total length divisible by twice CP")
    counts = [bisect_left(edges, (j + 1) * width) - bisect_right(edges, j * width) + 1
              for j in range(n)]
    if any(counts[i] + counts[-1-i] > 64 for i in range(world_size)):
        raise ValueError("Zigzag supports up to 64 local pieces across both halves")
    front, back = (build_contiguous_metadata(edges, rank=j, world_size=n)
                   for j in (rank, n - 1 - rank))
    local = front.cu_seqlens + tuple(width + x for x in back.cu_seqlens[1:])
    return KcpBatchMetadata(
        edges, local, rank, front.pre_num_ranks, back.post_num_ranks,
        front.num_chunks + back.num_chunks, front.exchange_mode, front.span_all_ranks_tolerant,
        front.global_seq_start, (front.pre_num_ranks, back.pre_num_ranks),
        (front.post_num_ranks, back.post_num_ranks),
        front.local_seg_seq_ids + back.local_seg_seq_ids,
        front.local_seg_is_final + back.local_seg_is_final, front.num_segments)


@dataclass(frozen=True)
class FlashKdaCpContext:
    """Packed boundaries and dependencies for one CP batch.

    ``local_cu_seqlens`` is a read-only device tensor. Do not mutate it in place.
    """

    session: "FlashKdaCpSession"
    metadata: object
    local_cu_seqlens: object  # Read-only cached device tensor; do not mutate in place.
    pre_num_ranks_by_part: object
    post_num_ranks_by_part: object
    partition_layout: int = 0
    front_num_seqs: int = 0
    exchange_mode: int = 0
    batch_id: int = 0
    _comm: object = field(default=None, repr=False, compare=False)

    @property
    def local_seg_seq_ids(self) -> tuple[int, ...]:
        return self.metadata.local_seg_seq_ids

    @property
    def local_seg_is_final(self) -> tuple[bool, ...]:
        return self.metadata.local_seg_is_final

    @property
    def cu_seqlens(self):
        return self.metadata.cu_seqlens


def _context_cpu_boundaries(cu_seqlens, cu_seqlens_cpu):
    import torch

    primary_is_tensor = isinstance(cu_seqlens, torch.Tensor)
    if primary_is_tensor and (cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64)):
        raise ValueError("cu_seqlens must be a one-dimensional INT32 or INT64 tensor")
    on_device = primary_is_tensor and cu_seqlens.device.type != "cpu"
    if cu_seqlens_cpu is None:
        return cu_seqlens.cpu() if on_device else cu_seqlens
    if isinstance(cu_seqlens_cpu, torch.Tensor) and (
        cu_seqlens_cpu.device.type != "cpu" or cu_seqlens_cpu.ndim != 1
        or cu_seqlens_cpu.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens_cpu must be a one-dimensional CPU INT32 or INT64 tensor")
    mirror = global_boundary_offsets(cu_seqlens_cpu)
    if on_device:
        if len(mirror) != cu_seqlens.numel():
            raise ValueError("cu_seqlens_cpu must have the same length as cu_seqlens")
        return mirror
    primary = global_boundary_offsets(cu_seqlens)
    if primary != mirror:
        raise ValueError("cu_seqlens_cpu must match CPU cu_seqlens")
    return primary


def build_flash_kda_cp_context(cu_seqlens=None, *, session, partition_layout="contiguous",
                               cu_seqlens_cpu=None, tokens_per_rank=None):
    """Build one dense or packed context on the session stream."""
    import torch
    from .session import FlashKdaCpSession, _agree

    if not isinstance(session, FlashKdaCpSession):
        raise TypeError("expected FlashKdaCpSession")
    session._check()
    error = None
    signature = None
    try:
        if cu_seqlens is None:
            length = session.max_tokens_per_rank if tokens_per_rank is None else tokens_per_rank
            if type(length) is not int or length < 1 or cu_seqlens_cpu is not None:
                raise ValueError("dense input requires a positive local length and no boundary mirror")
            edges = (0, length * session.world_size)
        else:
            edges = _context_cpu_boundaries(cu_seqlens, cu_seqlens_cpu)
        zigzag = partition_layout == "zigzag"
        if zigzag:
            m = build_zigzag_metadata(edges, rank=session.rank, world_size=session.world_size)
        else:
            m = build_contiguous_metadata(edges, rank=session.rank, world_size=session.world_size,
                                      partition_layout=partition_layout)
        if tokens_per_rank is not None and tokens_per_rank != m.num_tokens:
            raise ValueError("inconsistent local length")
        if session.max_tokens_per_rank is not None and m.num_tokens > session.max_tokens_per_rank:
            raise ValueError("session token capacity exceeded")
        # Zigzag has already checked the two pieces owned by each rank.
        # Adjacent global slices can have more than 64 segments in total.
        if not zigzag and (m.num_tokens > MAX_I32 - 64 or any(
            bisect_left(m.global_cu_seqlens, (r + 1) * m.num_tokens)
            - bisect_right(m.global_cu_seqlens, r * m.num_tokens) + 1 > 64
            for r in range(session.world_size)
        )):
            raise ValueError("A3 supports up to 64 local segments")
        signature = partition_layout, m.global_cu_seqlens
    except (ValueError, TypeError, NotImplementedError) as exc:
        error = exc
    if session.strict_agree:
        _agree(session.group, signature, error)
    if error:
        raise error
    session._batch_id += 1
    # Bounded, stream-local reuse. Retain both owners under the same key.
    cache = session._boundaries
    if cache is None or cache[:2] != (m.global_cu_seqlens, m.cu_seqlens):
        cache = (m.global_cu_seqlens, m.cu_seqlens,
                 torch.tensor(m.global_cu_seqlens, dtype=torch.int64, device=session.device),
                 torch.tensor(m.cu_seqlens, dtype=torch.int32, device=session.device))
        session._boundaries = cache
    return FlashKdaCpContext(
        session, m, cache[3],
        torch.tensor(m.part_pre or [m.pre_num_ranks], dtype=torch.int64, device="cpu"),
        torch.tensor(m.part_post or [m.post_num_ranks], dtype=torch.int64, device="cpu"),
        partition_layout=int(zigzag), front_num_seqs=m.front_count,
        exchange_mode=6 if m.exchange_mode else 0, batch_id=session._batch_id,
        _comm=cache[2],
    )
