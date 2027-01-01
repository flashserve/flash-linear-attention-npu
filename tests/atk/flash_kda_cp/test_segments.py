# SPDX-License-Identifier: BSD-3-Clause
"""Dynamic and inline plans on the same immutable session. One worker per PE."""
import ctypes
import hashlib
import json
import time

import torch

from test_extended import build_flash_kda_cp_context, flash_kda_cp
import test_cache
import test_cache_exact


def boundaries(p, count, zig, kind):
    # Each half owns at least one token. Last pieces can cross a shard or the fold.
    width = (count + 1)//2 if zig else count
    width += 131 if kind != "equal" else 0
    edges = [0]
    for j in range(p * (2 if zig else 1)):
        side = int(zig and j >= p)
        pieces = ((count+1)//2 if not side else count//2) if zig else count
        if kind == "one" and j:
            pieces = 1
        base = j * width
        cut = pieces//2
        edges.extend(base + a + (130 if kind == "mix" and a > cut else 0) for a in range(1, pieces))
        if kind == "equal" or (kind == "break" and j+1 == p):
            edges.append(base + width)
    if edges[-1] != base + width:
        edges.append(base + width)
    return edges, width


def exact(session, count, zig, kind, hv, record=False):
    r, p = session.rank, session.world_size
    part = "zigzag" if zig else "contiguous"
    edges, w = boundaries(p, count, zig, kind)
    start = time.perf_counter_ns()
    ctx = build_flash_kda_cp_context(edges, session=session, partition_layout=part)
    torch.npu.synchronize()
    host = (time.perf_counter_ns()-start)/1000
    m = ctx.metadata
    if kind != "one":
        assert m.num_segments == count
    idx = torch.cat([torch.arange(j*w, (j+1)*w) for j in ((r, 2*p-1-r) if zig else (r,))])
    t = idx.numel()
    # Global recurrence: the most recent beta=1 replaces state row 0, and all
    # other rows stay zero. A new sequence clears the row even if beta=0.
    limits = torch.tensor(edges)
    def last(a):
        first = limits[torch.searchsorted(limits, a, right=True)-1]
        return torch.where(a-a.remainder(3) >= first, a-a.remainder(3), -1)
    def values(i):
        data = (i[:, None, None]*3 + torch.arange(hv)[None, :, None]*7 + torch.arange(128)) % 97 - 48
        return data.masked_fill((i < 0)[:, None, None], 0).bfloat16()
    q = torch.zeros(1, 1, t, 128, dtype=torch.bfloat16)
    q[..., 0] = 1
    q = q.npu()
    v = values(idx).transpose(0,1).contiguous()[None].npu()
    g = torch.zeros_like(v)
    beta = (idx % 3 == 0).bfloat16().expand(1,hv,t).contiguous().npu()
    opts = dict(cp_context=ctx, layout="BNSD", scale=1., return_intermediate_states=record,
                output_final_state=record)
    result = flash_kda_cp(q, q, v, g, beta, **opts)
    session.check_completion()
    assert sum(x is not None for x in result) == (3 if record else 1)
    expected = {"out": values(last(idx))[None]}
    if record:
        pos = m.cu_seqlens
        blocks = [j for a,b in zip(pos,pos[1:]) for j in range(a,b,64)]
        assert m.num_chunks == len(blocks)
        def state(i, dtype):
            out = torch.zeros(len(i), hv, 128, 128, dtype=dtype)
            out[:,:,0] = values(i)
            return out
        before = idx[blocks]
        prev = torch.where(torch.isin(before, limits), -1, last(before-1))
        expected["h"] = state(prev, torch.bfloat16)
        expected["final_state"] = state(last(idx[torch.tensor(pos[1:])-1]), torch.float32)
    hashes = {}
    for name, ref in expected.items():
        got = getattr(result, name).cpu()
        if got.dtype != ref.dtype or not torch.equal(got, ref):
            torch.save(dict(actual=got, expected=ref), f"seg_{r}_{count}_{name}.pt")
            raise AssertionError((r, count, part, kind, name, got.shape, ref.shape))
        hashes[name] = hashlib.sha256(got.view(torch.uint8).numpy()).hexdigest()
    print("SEG", json.dumps([part,count,kind,hv,m.num_segments,m.num_chunks,host,
                             8*len(edges)+4*len(m.cu_seqlens),hashes]))


def accuracy(s, smoke=False, legacy=False):
    p, r = s.world_size, s.rank
    counts = [63,64] if legacy else [64,65,63] if smoke else [63,64,65,127,128,129,255,256,257,512,1024,2048,64]
    for n in counts:
        for z in (False,True):
            exact(s,n,z,"equal",1,n<=129)
    if not legacy:
        for z in (False,True):
            for kind in ("one","mix","break"):
                exact(s,65,z,kind,2,True)
            if not smoke:
                for hv in (4,24,128):
                    exact(s,65,z,"mix",hv)
    if p <= 8:
        for z in (False, True):
            width = 130
            edges = list(range(63 if legacy else 69)) + [p*width*(1+int(z))]
            test_cache_exact.check(s,p,r,width,z,edges,z)
        jobs = [("plain",False,False,False,False,"TND"),("h",True,False,True,True,"NTD"),
                ("recompute",False,True,False,False,"BNSD"),("full",True,True,True,True,"BSND")]
        result = []
        for z in (False,True):
            for mode,norm,sig,seed,vk,fmt in jobs:
                tag = f"{'inline' if legacy else 'dynamic'}_{int(z)}_{mode}"
                result.append(test_cache.sample(s,tag,83,z,mode,norm,sig,seed,vk,fmt))
        assert all(result)
    print("ACCURACY_OK",r)


def profile(s, pe, stream, mode):
    """Print one marker per launch. Only msprof Task Duration enters timing."""
    barrier = s._lib.aclshmemx_barrier_all_on_stream
    barrier.argtypes = [ctypes.c_void_p]
    barrier.restype = None
    p = s.world_size
    legacy = mode.startswith("l")
    if legacy:
        shapes = [(1, "dense", 4), (1, "dense", 32), (63, "equal", 1), (64, "mix", 4)]
    else:
        shapes = [(65,"equal",1),(129,"one",2),(257,"mix",4),(512,"equal",1),
                  (1024,"equal",1),(2048,"equal",1),(65,"mix",24),(65,"equal",128)]
    for n,kind,hv in shapes:
        for z in (False,True):
            part = "zigzag" if z else "contiguous"
            if kind == "dense":
                edges,t = [0,2048*p],2048
            else:
                edges,w = boundaries(p,n,z,kind)
                t = w*(2 if z else 1)
            h = max(1,hv//2)
            torch.manual_seed(713+pe)
            torch.npu.manual_seed(713+pe)
            def sample(*shape):
                return torch.empty(shape, dtype=torch.bfloat16,device="npu").normal_()
            q,k,v,g = [sample(1,d,t,128) for d in (h,h,hv,hv)]
            beta = sample(1,hv,t)
            alpha = torch.zeros(hv,device="npu")
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            ctx = build_flash_kda_cp_context(edges,session=s,partition_layout=part)
            torch.npu.synchronize()
            host = (time.perf_counter_ns()-start)/1000
            m = ctx.metadata
            for policy in ("plain","h","recompute","full"):
                if policy != "plain" and (hv*m.num_segments > 1600 or hv*m.num_chunks > 2200):
                    continue
                q.requires_grad_(policy in ("recompute","full"))
                kw = dict(cp_context=ctx,layout="BNSD",A_log=alpha,use_gate_in_kernel=True,
                          use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,safe_gate=True,
                          lower_bound=-5.,return_intermediate_states=policy=="h",disable_recompute=policy=="full")
                torch.npu.synchronize()
                base = torch.npu.memory_allocated()
                torch.npu.reset_peak_memory_stats()
                checksum = ""
                for step in range(4):
                    barrier(stream)
                    result = flash_kda_cp(q,k,v,g,beta,**kw)
                    torch.npu.synchronize()
                    s.check_completion()
                    peak = torch.npu.max_memory_allocated()-base
                    if not step:
                        digest = hashlib.sha256()
                        for x in result:
                            if x is not None:
                                digest.update(x.cpu().view(torch.uint8).numpy())
                        checksum = digest.hexdigest()
                    print("PERF", json.dumps([part,n,kind,hv,policy,step,host,m.num_segments,
                                             m.num_chunks,peak,checksum,t,8*len(edges)+4*len(m.cu_seqlens)]))
                    del result
    print("PERF_OK",pe)
