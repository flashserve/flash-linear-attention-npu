# SPDX-License-Identifier: BSD-3-Clause
"""Host encoders for the SHMEM KCP session and continuous CP batch descriptors."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from operator import index


KCP_EXCHANGE_NONE = 0
KCP_EXCHANGE_ALL_GATHER = 1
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


@dataclass(frozen=True)
class FlashKdaCpContext:
    """Packed boundaries and dependencies for one CP batch."""

    session: "FlashKdaCpSession"
    metadata: object
    local_cu_seqlens: object
    pre_num_ranks_by_part: object
    post_num_ranks_by_part: object
    partition_layout: int = 0
    front_num_seqs: int = 0
    exchange_mode: int = 0
    batch_id: int = 0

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


def _build_context(session, cu_seqlens, partition_layout, *, cu_seqlens_cpu=None):
    """Bind this batch without rebuilding the communication window."""
    import torch

    from .session import _agree, _require_eager

    state = session._shmem
    if state.handle is None:
        raise RuntimeError("FlashKdaCpSession is closed")
    metadata = local = pre = post = error = None
    try:
        _require_eager(torch.npu)
        boundaries = _context_cpu_boundaries(cu_seqlens, cu_seqlens_cpu)
        metadata = build_contiguous_metadata(
            boundaries, rank=session.rank, world_size=session.world_size, partition_layout=partition_layout,
        )
        if torch.npu.current_stream(state.device) != state.stream:
            raise ValueError("KCP batch metadata must be created on the context's stream")
        local = torch.tensor(metadata.cu_seqlens, dtype=torch.int32, device=state.device)
        pre = torch.tensor((metadata.pre_num_ranks,), dtype=torch.int64, device="cpu")
        post = torch.tensor((metadata.post_num_ranks,), dtype=torch.int64, device="cpu")
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        error = exc if isinstance(exc, NotImplementedError) else str(exc)
    _agree(state.group, metadata.global_cu_seqlens if metadata is not None else None, error)
    session._batch_id += 1
    return FlashKdaCpContext(
        session, metadata, local_cu_seqlens=local, pre_num_ranks_by_part=pre,
        post_num_ranks_by_part=post, exchange_mode=state.exchange_mode if metadata.exchange_mode else 0,
        batch_id=session._batch_id,
    )


def build_flash_kda_cp_context(cu_seqlens, *, session, partition_layout="contiguous",
                               cu_seqlens_cpu=None):
    """Bind a batch's global packed boundaries to an existing SHMEM session."""
    from .session import FlashKdaCpSession

    if not isinstance(session, FlashKdaCpSession):
        raise TypeError("session must come from create_flash_kda_cp_session")
    return _build_context(session, cu_seqlens, partition_layout, cu_seqlens_cpu=cu_seqlens_cpu)
