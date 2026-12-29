# SPDX-License-Identifier: BSD-3-Clause
"""Smoke the public API with validated distributed metadata on two ranks."""
from pathlib import Path
import os
import sys
import types
import torch
import torch_npu
import torch.distributed as dist


def run():
    here = Path(__file__).resolve().parents[3]
    pkg = types.ModuleType("fla_npu")
    pkg.__path__ = [str(here / "torch_custom/fla_npu/fla_npu")]
    sys.modules["fla_npu"] = pkg
    from fla_npu.cp import create_flash_kda_cp_session, build_flash_kda_cp_context, flash_kda_cp

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    rank = int(os.environ["RANK"])
    sh = Path.cwd() / ("shmem" + str(rank))
    sh.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(sh), SHMEM_LOG_LEVEL="WARN")
    dist.init_process_group("gloo")
    session = create_flash_kda_cp_session(cp_group=dist.group.WORLD, num_heads=32, strict_agree=True)
    try:
        mode = sys.argv[1]
        layout = "contiguous" if mode == "base" else "zigzag"
        ctx = build_flash_kda_cp_context([0, 65, 256, 520], session=session, partition_layout=layout)
        if layout == "zigzag":
            # 63 + 1 per Zigzag rank. The first contiguous slice has 126.
            packed = list(range(63)) + list(range(130,193)) + [260,390,520]
            dense = build_flash_kda_cp_context(packed, session=session, partition_layout=layout)
            assert dense.metadata.num_segments == 64
            extra = build_flash_kda_cp_context(sorted(packed + [63]), session=session, partition_layout=layout)
            assert extra.metadata.num_segments == (65 if rank == 0 else 64)
            for bad in ([0, 519], [0, 518], [0, 12, 12, 520]):
                try:
                    build_flash_kda_cp_context(bad, session=session, partition_layout=layout)
                except (ValueError, RuntimeError):
                    pass
                else:
                    raise AssertionError(bad)
        torch.manual_seed(2971 + rank)
        q, k, v, g, b = [torch.randn(260, h, 128, dtype=torch.bfloat16) for h in [8,8,32,32,32]]
        host = [q, k, v, g, b[:, :, 0].contiguous()]
        ref = None
        for fmt in ["NTD", "TND", "BNSD", "BSND"]:
            parts = []
            for x in host:
                a = x if fmt in ("TND", "BSND") else x.transpose(0, 1).contiguous()
                parts.append((a.unsqueeze(0) if fmt.startswith("B") else a).npu())
            print("testing", fmt, flush=True)
            y = flash_kda_cp(*parts, layout=fmt, cp_context=ctx, use_qk_l2norm_in_kernel=True,
                             use_gate_in_kernel=True, lower_bound=-5., safe_gate=True,
                             use_beta_sigmoid_in_kernel=True).out.cpu().view(260, 32, 128)
            session.check_completion()
            assert torch.isfinite(y).all()
            if ref is None:
                ref = y
            else:
                assert torch.equal(y, ref)
            print("matched", fmt, flush=True)
    finally:
        session.close()
        dist.destroy_process_group()
    print("validated", rank, flush=True)


if __name__ == "__main__":
    run()
