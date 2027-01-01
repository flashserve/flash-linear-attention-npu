# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Immutable CP partition plans. No distributed calls, device reads or mutable epochs."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from operator import index

CHUNK_SIZE = 64


@dataclass(frozen=True)
class Segment:
    seq: int
    slot: int
    rank: int
    start: int
    stop: int
    local_start: int

    @property
    def chunks(self):
        return (self.stop - self.start + CHUNK_SIZE - 1) // CHUNK_SIZE

    def cuts(self):
        return tuple(sorted({self.chunks * n // 4 for n in range(4)}))


@dataclass(frozen=True)
class Partition:
    cu_seqlens: tuple
    pre_num_ranks: tuple
    post_num_ranks: tuple
    front_num_seqs: int
    segments: tuple


@dataclass(frozen=True)
class Plan:
    boundaries: tuple
    layout: str
    rank_to_pe: tuple
    partitions: tuple
    chains: tuple
    # Each group is a logically contiguous run on one host.
    groups: tuple


def _ints(values):
    result = []
    for value in values:
        if isinstance(value, bool):
            raise TypeError("boolean metadata is invalid")
        result.append(index(value))
    return tuple(result)


def build_plan(cu_seqlens, rank_to_pe, *, layout="contiguous", hosts_by_pe=None):
    """Use global host boundaries and an explicit PE permutation.

    Unknown topology conservatively uses singleton groups. Cache only structural
    metadata here. Dtype, gate mode and core configuration belong to kernel selection.
    """
    edges = _ints(cu_seqlens)
    pes = _ints(rank_to_pe)
    if not 2 <= len(pes) <= 128 or sorted(pes) != list(range(len(pes))):
        raise ValueError("expected a permutation of 2..128 PEs")
    if layout not in ("contiguous", "zigzag"):
        raise ValueError("unsupported partition layout")
    if len(edges) < 2 or edges[0] or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("cu_seqlens must strictly increase from zero")
    slots = len(pes) * (2 if layout == "zigzag" else 1)
    if edges[-1] % slots or edges[-1] // len(pes) > 2**31 - 1:
        raise ValueError("every logical slot must have the same positive token count")
    hosts = tuple(range(len(pes))) if hosts_by_pe is None else _ints(hosts_by_pe)
    if len(hosts) != len(pes) or min(hosts) < 0:
        raise ValueError("missing physical host mapping")
    return _partition(edges, pes, layout, hosts)


@lru_cache(maxsize=32)
def _partition(edges, pes, layout, hosts):
    ranks = tuple(range(len(pes)))
    owners = ranks if layout == "contiguous" else ranks + ranks[::-1]
    width = edges[-1] // len(owners)
    by_rank = [[] for _ in ranks]
    chains = [[] for _ in edges[1:]]
    pre = [[] for _ in ranks]
    post = [[] for _ in ranks]
    front = [0] * len(pes)
    seq = 0
    for slot, rank in enumerate(owners):
        lo, hi = slot * width, (slot + 1) * width
        base = width if slot >= len(pes) else 0
        pre[rank].append(slot - edges[seq] // width)
        pos = lo
        while pos < hi:
            end = min(edges[seq + 1], hi)
            segment = Segment(seq, slot, rank, pos, end, base + pos - lo)
            by_rank[rank].append(segment)
            chains[seq].append(segment)
            pos = end
            if pos == hi:
                post[rank].append((edges[seq + 1] - 1) // width - slot)
            if end == edges[seq + 1]:
                seq += 1
        if base == 0:
            front[rank] = len(by_rank[rank])

    partitions = []
    for rank, segments in enumerate(by_rank):
        local = tuple(seg.local_start for seg in segments) + (edges[-1] // len(pes),)
        partitions.append(Partition(local, tuple(pre[rank]), tuple(post[rank]),
                                    front[rank], tuple(segments)))
    groups = tuple(tuple(tuple(run) for _, run in groupby(chain, key=lambda seg: hosts[pes[seg.rank]]))
                   for chain in chains)
    return Plan(edges, layout, pes, tuple(partitions), tuple(map(tuple, chains)), groups)


def local_neighbors(cu_seqlens, rank, world, pre, post, *, layout="contiguous"):
    """C0 can use only local FLA metadata. Other scans need the global chains.

    Return adjacent logical slots, keeping the two halves of Zigzag distinct.
    """
    edges = _ints(cu_seqlens)
    if not 2 <= world <= 128 or not 0 <= rank < world or layout not in ("contiguous", "zigzag"):
        raise ValueError("invalid CP rank or layout")
    if len(edges) < 2 or edges[0] or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("invalid local boundaries")
    slots = (rank,) if layout == "contiguous" else (rank, 2 * world - 1 - rank)
    if len(slots) == 2 and (edges[-1] % 2 or edges[-1] // 2 not in edges):
        raise ValueError("zigzag requires a local midpoint boundary")
    if pre is None or post is None:
        raise ValueError("unknown local dependencies")
    if layout == "contiguous":
        if not isinstance(pre, (tuple, list)):
            pre = (pre,)
        if not isinstance(post, (tuple, list)):
            post = (post,)
    before, after = _ints(pre), _ints(post)
    if len(before) != len(slots) or len(after) != len(slots):
        raise ValueError("expected dependency counts for every part")
    result = []
    for slot, left, right in zip(slots, before, after):
        if not 0 <= left <= slot or not 0 <= right < world * len(slots) - slot:
            raise ValueError("dependencies outside the CP group")
        result.append((slot - 1 if left else None, slot + 1 if right else None))
    if len(slots) == 2 and rank == world - 1 and bool(after[0]) != bool(before[1]):
        raise ValueError("inconsistent same-rank handoff")
    return tuple(result)
