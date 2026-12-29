# SPDX-License-Identifier: BSD-3-Clause
"""Run under msprof as bench_cache.py base|saved <cube budget or 0>, one process per PE."""
import ctypes
import json
import os
import sys
from pathlib import Path

import torch
import torch_npu

from test_extended import FlashKdaCpSession, build_flash_kda_cp_context, flash_kda_cp


def run_case(session, barrier, stream, pe, world, tokens, h, hv, partition):
    torch.manual_seed(1911 + pe)
    torch.npu.manual_seed(1911 + pe)
    ctx = build_flash_kda_cp_context([0, tokens * world], session=session, partition_layout=partition)

    def sample(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device="npu").normal_()

    q, k = [sample(1, h, tokens, 128) for _ in range(2)]
    v, g = [sample(1, hv, tokens, 128) for _ in range(2)]
    beta = sample(1, hv, tokens)
    alpha = torch.zeros(hv, device="npu")
    inputs = (q, k, v, g, beta)
    split = tuple(torch.stack([a, a], dim=3)[:, :, :, 0] for a in inputs)
    seq = tuple(a.transpose(1, 2).contiguous() for a in inputs)
    options = ["plain", "slice", "BSND"]
    if sys.argv[1] == "saved":
        options.extend(["h", "recompute", "full"])
    control = None
    for option in options:
        args = split if option == "slice" else seq if option == "BSND" else inputs
        q.requires_grad_(option in ("recompute", "full"))
        kwargs = dict(cp_context=ctx, layout="BSND" if option == "BSND" else "BNSD",
                      A_log=alpha, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                      use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.,
                      return_intermediate_states=option == "h", disable_recompute=option == "full")
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        base = torch.npu.memory_allocated()
        for repeat in range(6):
            barrier(stream)
            result = flash_kda_cp(*args, **kwargs)
            torch.npu.synchronize()
            session.check_completion()
            if repeat < 5:
                del result
        peak = torch.npu.max_memory_allocated() - base
        tensors = sum(t.numel()*t.element_size() for t in result if t is not None)
        out = result.out.cpu().float()
        if control is None:
            control = out
        assert torch.isfinite(out).all()
        delta = (out-control).norm()/control.norm().clamp_min(1e-30)
        print("SAMPLE", json.dumps([tokens,h,hv,partition,option,peak,tensors,float(delta)]), flush=True)
        del result


def main():
    world = int(os.environ["WORLD_SIZE"])
    pe = int(os.environ["RANK"])
    assert 2 <= world <= 64
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    path = Path.cwd() / ("shmem" + str(pe))
    path.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(path), SHMEM_LOG_LEVEL="WARN")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    cap = int(sys.argv[2])
    if cap:
        rt = ctypes.CDLL("libascendcl.so")
        for kind, value in enumerate([cap, 2 * cap]):
            assert rt.aclrtSetStreamResLimit(stream, kind, value) == 0
            observed = ctypes.c_uint32()
            assert rt.aclrtGetStreamResLimit(stream, kind, ctypes.byref(observed)) == 0
            assert observed.value == value
    session = FlashKdaCpSession(None, pe, world, min(16, world), 128, None, False, os.environ["BOOTSTRAP"])
    try:
        barrier = session._lib.aclshmemx_barrier_all_on_stream
        barrier.argtypes = [ctypes.c_void_p]
        barrier.restype = None
        for tokens, h, hv in [(2048, 2, 4)]:
            for partition in ("contiguous", "zigzag"):
                run_case(session, barrier, stream, pe, world, tokens, h, hv, partition)
    finally:
        session.close()
    print("validated", pe, flush=True)


if __name__ == "__main__":
    main()
