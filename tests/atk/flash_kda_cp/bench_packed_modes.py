# SPDX-License-Identifier: BSD-3-Clause
"""Packed A3 timing with one worker per PE, as in run_parallel.py.

Use msprof op_summary MIX_AIC Task Duration(us). PERF retains the original
test_segments column order. PACKED describes the same case before warmup.
Neither Host time nor the declared protocol identifies device latency or the
actual kernel. Check the launch symbol and Block Num on every PE.
"""
import argparse
from bisect import bisect_left, bisect_right
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from test_extended import FlashKdaCpSession, build_flash_kda_cp_context, flash_kda_cp
from test_segments import boundaries
from fla_npu.cp import estimate_flash_kda_cp_memory_bytes


POLICIES = ("plain", "h", "recompute", "both", "full")
PROTOCOLS = {"auto": "auto", "c1": "intra_direct_relay",
             "db": "ptp_scan_em", "mr": "hierarchical_scan"}


def shapes(world, suite):
    if suite in ("focus", "all"):
        for kind, hv in (("equal", 1), ("mix", 4)):
            for n in (63, 64, 65):
                for zig in (False, True):
                    edges, width = boundaries(world, n, zig, kind)
                    yield kind + str(n), kind, hv, zig, width, edges
    if suite in ("broad", "all"):
        for zig in (False, True):
            width = 2048
            end = width * world * (1 + zig)
            # The first and last shards share rank zero in the folded layout.
            # A long center request retains >= 1024 rows in every shard.
            menus = [
                ("dense", [0, end], (4,)),
                ("fringe", [0, 17, 64, end - 31, end], (4, 16)),
                ("overflow", list(range(65 - 2 * zig)) + [end - 31, end], (4, 16, 24)),
                ("private", list(range(66)) + list(range(end - 65, end + 1)), (4, 16)),
                ("split", [0, end // 2, end], (4, 16)),
                ("bridge", [0, end // 2 + width // 2, end], (16,)),
            ]
            for kind, edges, heads in menus:
                for hv in heads:
                    yield kind + str(hv), kind, hv, zig, width, edges


def describe(world, rank, zig, width, edges):
    """Compute local C64 spans directly from natural-order intersections."""
    parts = world * (1 + zig)
    if edges[0] != 0 or edges[-1] != parts * width or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("invalid packed edges")
    counts = [0] * world
    ids, lengths, linked = [], [], []
    for j in range(parts):
        a, b = j * width, (j + 1) * width
        begin, stop = bisect_right(edges, a) - 1, bisect_left(edges, b)
        owner = min(j, parts - 1 - j) if zig else j
        counts[owner] += stop - begin
        if owner != rank:
            continue
        for i in range(begin, stop):
            left, right = max(a, edges[i]), min(b, edges[i + 1])
            if left > edges[i] or right < edges[i + 1]:
                # Logical shard, local segment, predecessor, successor, rows.
                linked.append((j, len(ids), left > edges[i], right < edges[i+1], right-left))
            lengths.append(right - left)
            ids.append(i)
    assert sum(lengths) == width * (1 + zig)
    return counts, ids, lengths, linked


def checksum(xs):
    h = hashlib.sha256()
    for x in xs:
        if x is not None:
            h.update(x.detach().cpu().view(torch.uint8).numpy())
    return h.hexdigest()


def options(value):
    return tuple(value.split(",")) if isinstance(value, str) else tuple(value)


def profile(s, pe, stream, suite="focus", *, protocol="auto", warmup=1, repeats=3,
            reverse=False, select=None, policies=None, partition=None):
    """Emit steps 0..warmup+repeats-1. Discard steps below warmup."""
    p, r = s.world_size, s.rank
    if protocol == "c1" and p > s.local_world_size:
        raise ValueError("explicit relay requires a single host")
    jobs = list(shapes(p, suite))
    if select is not None:
        keys = set(options(select))
        valid = {key for tag, kind, *_ in jobs for key in (tag, kind)}
        if not keys <= valid:
            raise ValueError(f"unknown cases {keys - valid}")
        jobs = [j for j in jobs if keys.intersection(j[:2])]
    if partition is not None:
        if partition not in ("contiguous", "zigzag"):
            raise ValueError("unknown partition")
        jobs = [j for j in jobs if j[3] == (partition == "zigzag")]
    modes = options(policies) if policies is not None else POLICIES
    if not jobs or not modes or not set(modes) <= set(POLICIES) or len(set(modes)) != len(modes):
        raise ValueError("empty selection or invalid policies")
    if warmup < 1 or repeats < 1:
        raise ValueError("need a warmup and at least one timed round")
    if reverse:
        jobs.reverse()
        modes = modes[::-1]
    code = tuple(PROTOCOLS).index(protocol)
    if code != s._protocol:
        if s._lib.FlashKdaCpConfigure(code, 0):
            raise RuntimeError("changing protocol requires a fresh session")
        s._protocol = code
    barrier = s._lib.aclshmemx_barrier_all_on_stream
    barrier.argtypes = [ctypes.c_void_p]
    barrier.restype = None
    for tag, kind, hv, zig, width, edges in jobs:
        part = "zigzag" if zig else "contiguous"
        t, h = width * (1 + zig), max(1, hv // 2)
        counts, ids, lengths, linked = describe(p, r, zig, width, edges)
        n = max(counts)
        if kind == "overflow":
            assert n == counts[0] == 65 and max(counts[1:]) <= 64
        if kind in ("equal", "mix"):
            assert min(counts) == n and tag == kind + str(n)
        # Exact same generator, layout and seeds as test_segments.profile.
        torch.manual_seed(713 + pe)
        torch.npu.manual_seed(713 + pe)

        def sample(*dims):
            return torch.empty(*dims, dtype=torch.bfloat16, device="npu").normal_()

        args = [sample(1, d, t, 128) for d in (h, h, hv, hv)]
        args.append(sample(1, hv, t))
        alpha = torch.zeros(hv, device="npu")
        input_hash = checksum([*args, alpha])
        edge_hash = hashlib.sha256(json.dumps(edges, separators=(",", ":")).encode()).hexdigest()
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        ctx = build_flash_kda_cp_context(edges, session=s, partition_layout=part)
        torch.npu.synchronize()
        host = (time.perf_counter_ns() - start) / 1000
        m = ctx.metadata
        assert m.num_segments == counts[r] and m.local_seg_seq_ids == tuple(ids)
        assert [b - a for a, b in zip(m.cu_seqlens, m.cu_seqlens[1:])] == lengths
        assert m.num_chunks == sum((x + 63) // 64 for x in lengths)
        meta = 8 * len(edges) + 4 * len(m.cu_seqlens)
        for policy in modes:
            train = policy in ("recompute", "both", "full")
            full, save_h = policy == "full", policy in ("h", "both")
            args[0].requires_grad_(train)
            kw = dict(cp_context=ctx, layout="BNSD", A_log=alpha, use_gate_in_kernel=True,
                      use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, safe_gate=True,
                      lower_bound=-5., return_intermediate_states=save_h, disable_recompute=full)
            mem = estimate_flash_kda_cp_memory_bytes(
                world_size=p, local_world_size=s.local_world_size, num_heads=hv, qk_heads=h,
                max_tokens_per_rank=t, num_segments=m.num_segments, num_chunks=m.num_chunks,
                partition_layout=part, enable_training=train, disable_recompute=full,
                return_intermediate_states=save_h, exchange_mode=PROTOCOLS[protocol])
            info = dict(tag=tag, kind=kind, policy=policy, partition=part, cp=p, rank=r, pe=pe,
                        protocol=protocol, warmup=warmup, repeats=repeats, t=t, h=h, hv=hv,
                        n=n, segments=m.num_segments, chunks=m.num_chunks, linked=linked,
                        private_segments=m.num_segments - len(linked), front=m.front_count,
                        pre=m.part_pre or (m.pre_num_ranks,), post=m.part_post or (m.post_num_ranks,),
                        edges_sha256=edge_hash, input_sha256=input_hash, context_bytes=meta,
                        host_context_us=host, workspace_bytes_est=mem["workspace_bytes_est"],
                        shmem_window_bytes_est=mem["shmem_window_bytes"])
            torch.npu.synchronize()
            base = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            for step in range(warmup + repeats):
                barrier(stream)
                result = flash_kda_cp(*args, **kw)
                torch.npu.synchronize()
                s.check_completion()
                peak = torch.npu.max_memory_allocated() - base
                if step == 0:
                    digest = checksum(result)
                    sizes = {k: x.numel() * x.element_size()
                             for k, x in result._asdict().items() if x is not None}
                    assert sizes["out"] == mem["out_bytes"]
                    cache = sum(sizes.values()) - sizes["out"]
                    assert cache == mem["cache_bytes"]
                    info.update(output_bytes=sizes, cache_bytes=cache, out_sha256=checksum([result.out]))
                    print("PACKED " + json.dumps(info, separators=(",", ":")), flush=True)
                mark = [part, n, kind, hv, policy, step, host, m.num_segments,
                        m.num_chunks, peak, digest, t, meta]
                print("PERF " + json.dumps(mark), flush=True)
                del result
    print(f"PERF_OK {pe}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("focus", "broad", "all"))
    parser.add_argument("--quota", type=int, default=0, choices=(0, 20))
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), default="auto")
    parser.add_argument("--select", help="comma-separated names such as mix64,overflow16")
    parser.add_argument("--policies", help="comma-separated policies in launch order")
    parser.add_argument("--partition", choices=("contiguous", "zigzag"))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    opt = parser.parse_args()
    pe, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    width = int(os.environ.get("LOCAL_WORLD_SIZE", min(16, world)))
    if world % 2 or not 2 <= world <= 128 or not 1 <= width <= 16 or world % width or not 0 <= local < width:
        parser.error("use an even CP size and equally populated nodes")
    torch.set_num_threads(1)
    torch.npu.set_device(local)
    log = Path.cwd() / f"shmem{pe}"
    log.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(log), SHMEM_LOG_LEVEL="WARN")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if opt.quota:
        runtime = ctypes.CDLL("libascendcl.so")
        for resource, limit in enumerate((opt.quota, 2 * opt.quota)):
            actual = ctypes.c_uint32()
            if (runtime.aclrtSetStreamResLimit(stream, resource, limit) or
                    runtime.aclrtGetStreamResLimit(stream, resource, ctypes.byref(actual)) or actual.value != limit):
                raise RuntimeError("failed to verify resource quota")
    topology = tuple(i ^ 1 for i in range(world)), tuple(i // width for i in range(world))
    with FlashKdaCpSession(None, pe ^ 1, world, width, 128, None, False,
                           os.environ["BOOTSTRAP"], topology) as session:
        profile(session, pe, stream, opt.suite, protocol=opt.protocol, warmup=opt.warmup,
                repeats=opt.repeats, reverse=opt.reverse, select=opt.select,
                policies=opt.policies, partition=opt.partition)
    print(f"validated {pe}", flush=True)


if __name__ == "__main__":
    main()
