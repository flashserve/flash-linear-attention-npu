# SPDX-License-Identifier: BSD-3-Clause
"""Run under msprof as bench_extended.py sweep <cube budget or 0>, one process per PE."""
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
    fg, fb = g.cpu().float().npu(), beta.cpu().float().npu()
    alpha = torch.zeros(hv, device="npu")
    bias = torch.zeros(hv, 128, device="npu")
    seed = torch.zeros(1, hv, 128, 128, device="npu")
    control = None
    for index, option in enumerate(("original", "g32", "beta32", "both32", "bias", "seed", "finalKV", "finalVK")):
        if sys.argv[1] == "small" and option not in ("original", "beta32", "seed", "finalKV", "finalVK"):
            continue
        # Cumulative from both32, with zero bias and zero seed to preserve the mathematical workload.
        options = dict(cp_context=ctx, layout="BNSD", A_log=alpha, use_qk_l2norm_in_kernel=True,
                       use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, safe_gate=True,
                       lower_bound=-5., dt_bias=bias if index >= 4 else None,
                       initial_state=seed if index >= 5 else None,
                       output_final_state=index >= 6, state_v_first=index == 7)
        x = fg if index == 1 or index >= 3 else g
        y = fb if index >= 2 else beta
        for repeat in range(6):
            torch.npu.synchronize()
            barrier(stream)
            result = flash_kda_cp(q, k, v, x, y, **options)
            torch.npu.synchronize()
            session.check_completion()
        # Only a diagnostic. Natural-order accuracy is tested by test_extended.py.
        actual = result.out.cpu().float()
        if control is None:
            control = actual
        delta = (actual - control).norm() / control.norm().clamp_min(1e-30)
        assert torch.isfinite(delta)
        if result.final_state is not None:
            assert result.final_state.cpu().isfinite().all()
        print("SAMPLE", json.dumps([tokens, h, hv, partition, option, float(delta)]), flush=True)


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
        shapes = [(2048, 1, 2), (2048, 2, 8), (2048, 8, 32), (8192, 4, 24)]
        for tokens, h, hv in (shapes[:1] if sys.argv[1] == "small" else shapes):
            for partition in ("contiguous", "zigzag"):
                run_case(session, barrier, stream, pe, world, tokens, h, hv, partition)
    finally:
        session.close()
    print("validated", pe, flush=True)


if __name__ == "__main__":
    main()
