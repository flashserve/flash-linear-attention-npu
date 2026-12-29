# SPDX-License-Identifier: BSD-3-Clause
"""Distributed checks of the A3 public session and positive-stride layouts."""
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from test_extended import build_flash_kda_cp_context, flash_kda_cp
from fla_npu.cp import FlashKdaCpSessionConfig, create_flash_kda_cp_session


def reject(fn):
    try:
        fn()
    except (TypeError, ValueError, NotImplementedError):
        return
    raise AssertionError("expected invalid configuration to fail")


def inputs(rank, hv, tokens):
    q = torch.zeros(2, tokens, 128, dtype=torch.bfloat16)
    q[..., 0] = 1
    v = ((torch.arange(hv*tokens*128).reshape(hv, tokens, 128) + rank) % 43 - 20).bfloat16()
    return q, q, v, torch.zeros_like(v), torch.ones(hv, tokens, dtype=q.dtype)


def make_view(a, layout, kind):
    seq = layout in ("TND", "BSND")
    if seq:
        a = a.transpose(0, 1)
    if layout.startswith("B"):
        a = a.unsqueeze(0)
    if kind == "transpose":
        i = int(layout.startswith("B"))
        return a.transpose(i, i+1).contiguous().npu().transpose(i, i+1)
    if kind == "slice":
        i = int(layout.startswith("B")) + int(not seq)
        return a.repeat_interleave(2, dim=i).contiguous().npu()[(slice(None),)*i + (slice(None, None, 2),)]
    if kind == "channel":
        return torch.stack((torch.zeros_like(a), a), dim=-1).contiguous().npu()[..., 1]
    return a.contiguous().npu()


def exercise(s, mode):
    t, rank = 130, s.rank
    ctx = build_flash_kda_cp_context(session=s, tokens_per_rank=t)
    again = build_flash_kda_cp_context(session=s, tokens_per_rank=t)
    assert ctx._comm is again._comm and ctx.local_cu_seqlens is again.local_cu_seqlens
    packed = build_flash_kda_cp_context([0, 33, s.world_size*t], session=s)
    assert packed._comm is not ctx._comm
    zig = build_flash_kda_cp_context(session=s, tokens_per_rank=t, partition_layout="zigzag")
    count = 0
    for context, hv in [(ctx, 2), (packed, 4), (zig, 4), (again, 2)]:
        xs = inputs(rank, hv, t)
        if mode == "auto" and (context is packed or context is zig):
            layouts = ("BNSD", "BSND", "NTD", "TND")
            kinds = ("dense", "slice", "transpose", "channel")
        else:
            layouts, kinds = ("NTD",), ("dense", "slice")
        for layout in layouts:
            for kind in kinds:
                print("VIEW", mode, context.batch_id, hv, layout, kind, flush=True)
                args = [make_view(a, layout, kind) for a in xs]
                result = flash_kda_cp(*args, layout=layout, cp_context=context, scale=1.)
                s.check_completion()
                assert all(x is None for x in result[2:])
                actual = result.out.cpu().reshape(t, hv, 128)
                expected = xs[2].transpose(0, 1)
                if not torch.equal(actual, expected):
                    torch.save((actual, expected), f"view_{rank}.pt")
                    raise AssertionError((layout, kind, (actual-expected).abs().max()))
                count += 1
    args = [x.contiguous().npu() for x in inputs(rank, 4, t)]
    def call(*a, **kwargs):
        return flash_kda_cp(*a, layout="NTD", cp_context=again, scale=1., **kwargs)
    reject(lambda: call(args[0][:1].expand_as(args[0]), *args[1:]))
    reject(lambda: call(*args, disable_recompute=True))
    reject(lambda: call(*args, return_intermediate_states=bool(rank)))
    args[0].requires_grad_(True)
    with torch.no_grad():
        reject(lambda: call(*args, disable_recompute=True))
    if mode in ("hierarchical_scan", "ptp_scan_em"):
        reject(lambda: call(*args))
    else:
        result = call(*args, disable_recompute=True)
        s.check_completion()
        assert result.h.size(0) == again.metadata.num_chunks
    if mode == "auto":
        # Wrap the host descriptor ring while retaining all earlier results.
        # Each step changes the output pointers and the true value of X.
        args = [a.detach() for a in args]
        args[0].requires_grad_(True)
        xs = inputs(rank, 4, t)
        pending = []
        for step in range(67):
            value = xs[2] + step
            args[2] = value.contiguous().npu()
            saved = call(*args, disable_recompute=True)
            pending.append((saved, value))
        s.check_completion()
        for step, (saved, value) in enumerate(pending):
            actual = saved.out.cpu()
            expected = value.transpose(0, 1)
            if not torch.equal(actual, expected):
                torch.save((actual, expected), f"async_{rank}_{step}.pt")
                raise AssertionError(step)
            # q=k=e0, beta=1, g=0. The first value of each chunk is
            # replaced by a residual against its incoming state row.
            actual = saved.v_new.cpu()[0, :, 1:, :]
            expected = value[:, 1:] - value[:, :-1]
            if not torch.equal(actual, expected):
                torch.save((actual, expected), f"residual_{rank}_{step}.pt")
                raise AssertionError(step)
        count += len(pending)
    return count


class ExitCheck(Exception):
    pass


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    path = Path.cwd() / ("shmem" + os.environ["RANK"])
    path.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(path), SHMEM_LOG_LEVEL="WARN")
    dist.init_process_group("gloo")
    mode = sys.argv[1]
    def create(**kwargs):
        return create_flash_kda_cp_session(cp_group=dist.group.WORLD, num_heads=4, strict_agree=True, **kwargs)
    try:
        for options in (dict(engine="unsupported"), dict(mr_force=True), dict(max_cache_mb=63),
                        dict(max_cache_mb=8193), dict(exchange_mode="ptp_scan_em", multiroot=True)):
            reject(lambda: create(**options))
        config = FlashKdaCpSessionConfig(exchange_mode=mode, max_cache_mb=64, engine="shmem")
        try:
            with create(config=config) as session:
                assert session.max_cache_mb == 64 and session.exchange_mode == mode
                count = exercise(session, mode)
                raise ExitCheck
        except ExitCheck:
            assert session.stream is None
            session.close()
        print("validated", mode, count, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()