# SPDX-License-Identifier: BSD-3-Clause
"""Deterministic, exactly representable C64 checkpoints and ABI boundaries."""
import os
from pathlib import Path

import torch

from test_extended import FlashKdaCpSession, build_flash_kda_cp_context, flash_kda_cp


def check(s, p, rank, width, zig, edges, vk):
    part = "zigzag" if zig else "contiguous"
    ctx = build_flash_kda_cp_context(edges, session=s, partition_layout=part)
    m = ctx.metadata
    pieces = (rank, 2*p-1-rank) if zig else (rank,)
    spans = [(j, max(i*width, left), min((i+1)*width, right))
             for i in pieces for j, (left, right) in enumerate(zip(edges, edges[1:]))
             if left < (i+1)*width and right > i*width]
    assert m.local_seg_seq_ids == tuple(j for j, _, _ in spans)
    assert m.local_seg_is_final == tuple(b == edges[j+1] for j, _, b in spans)
    idx = torch.cat([torch.arange(a, b) for _, a, b in spans])
    total, hv = len(idx), 4
    q = torch.zeros(2, total, 128, dtype=torch.bfloat16)
    q[:, :, 0] = 1
    gate = torch.zeros(hv, total, 128, dtype=torch.bfloat16)
    beta = torch.ones(hv, total, dtype=torch.bfloat16)
    def values(i):
        return ((i[:, None, None] * 3 + torch.arange(hv)[None, :, None]*5
                 + torch.arange(128)[None, None, :]) % 97 - 48).bfloat16()

    seed = torch.arange((len(edges)-1)*hv*128*128).reshape(-1,hv,128,128).remainder(31).float()
    mask = torch.arange(len(edges)-1) % 3 != 1
    seed[~mask] = float("nan")

    def state(j, t):
        data = seed[j].clone() if mask[j] else torch.zeros_like(seed[j])
        if t > edges[j]:
            data[:, 0] = values(torch.tensor([t-1]))[0]
        return data.transpose(-1, -2) if vk else data

    q = q.npu()
    val = values(idx).transpose(0,1).contiguous().npu()
    seed_arg = seed.transpose(-1, -2) if vk else seed
    args = (q, q, val, gate.npu(), beta.npu())
    opts = dict(cp_context=ctx, layout="NTD", scale=1., output_final_state=True,
                state_v_first=vk, initial_state=seed_arg.contiguous().npu(), has_initial_state=mask.npu())
    got = flash_kda_cp(*args, return_intermediate_states=True, **opts)
    trained = flash_kda_cp(q.detach().requires_grad_(), *args[1:], disable_recompute=True, **opts)
    s.check_completion()
    expected = {"out": values(idx), "final_state": torch.stack([state(j,b) for j,_,b in spans]),
                "H0": torch.stack([state(j,a) for j,a,_ in spans]),
                "h": torch.stack([state(j,t) for j,a,b in spans for t in range(a,b,64)]).bfloat16()}
    assert sum(x is not None for x in got) == 3 and m.num_chunks == len(expected["h"])
    for label, exp in expected.items():
        for run in ([trained] if label == "H0" else [got,trained]):
            actual = getattr(run,label).cpu()
            if not torch.equal(actual,exp):
                torch.save(dict(actual=actual,expected=exp),f"exact_{rank}_{width}_{label}.pt")
                raise AssertionError((label,width,zig,vk,int((actual!=exp).sum())))
    print("EXACT", width, part, len(spans), m.num_chunks, vk, flush=True)


def run():
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    r,p = int(os.environ["RANK"]),int(os.environ["WORLD_SIZE"])
    sh = Path.cwd()/f"shmem{r}"
    sh.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(sh), SHMEM_LOG_LEVEL="WARN")
    with FlashKdaCpSession(None,r,p,p,8,None,False,os.environ["BOOTSTRAP"]) as s:
        for w in (31,32,33,63,64,65,129):
            for zig in (False,True):
                n = w*p*(2 if zig else 1)
                for flags, edges in enumerate(([0,n], [0,3,n-5,n], [0,n//2,n])):
                    check(s,p,r,w,zig,edges,bool((flags+w)%2))
        for count in (63,64):
            check(s,p,r,count,False,list(range(count*p+1)),False)
        try:
            build_flash_kda_cp_context(list(range(65*p+1)),session=s)
        except ValueError:
            pass
        else:
            raise AssertionError("65 segments accepted")
    print("validated",r)


if __name__ == "__main__":
    run()
