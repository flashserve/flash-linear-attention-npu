# SPDX-License-Identifier: BSD-3-Clause
"""Output ownership, numerical checks and profiling for parallel cache routes."""
import ctypes
import hashlib
import json
import sys

import torch

from test_extended import build_flash_kda_cp_context, flash_kda_cp
import test_cache
import test_cache_exact


def configure(session, protocol):
    # Internal validation harness. Same session policy as the public factory.
    assert session._lib.FlashKdaCpConfigure(protocol,0) == 0
    session._protocol = protocol


def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def exercise(s, pe, part, t, hv, case, stream, verify=True):
    """Closed-form global solution. Sample every state row and padded cache lane."""
    p,r = s.world_size,s.rank
    zig = part=="zigzag"
    w = t//(1+zig)
    n = p*t
    edges = [0,n]
    if case=="split":edges = [0,n//2,n]
    if case=="mixed":edges = [0,33,w+7,n-35,n]
    if case=="packed":edges = [0,w//2,n-w//2,n]
    if case=="dynamic":edges = list(range(69))+[n]
    ctx=build_flash_kda_cp_context(edges,session=s,partition_layout=part)
    h=max(1,hv//2)
    shards=(r,2*p-1-r) if zig else (r,)
    spans=[(seq,max(i*w,a),min((i+1)*w,b)) for i in shards
           for seq,(a,b) in enumerate(zip(edges,edges[1:])) if a<(i+1)*w and b>i*w]
    idx=torch.cat([torch.arange(a,b) for _,a,b in spans])
    assert len(idx)==t and tuple(x[0] for x in spans)==ctx.metadata.local_seg_seq_ids
    tiles=[(j,u,min(b,u+64)) for j,a,b in spans for u in range(a,b,64)]
    assert ctx.metadata.num_chunks==len(tiles)
    barrier=s._lib.aclshmemx_barrier_all_on_stream
    barrier.argtypes=[ctypes.c_void_p]
    barrier.restype=None
    def val(pos):
        x=pos[:,None,None]+torch.arange(hv)[None,:,None]*5+torch.arange(128)
        return (x.remainder(61)-30).bfloat16()
    vk=zig
    if verify:
        q=torch.zeros(h,t,128,dtype=torch.bfloat16)
        q[:,:,0]=1
        v=val(idx).transpose(0,1).contiguous()
        raw=(q,q,v,torch.zeros_like(v),torch.ones(hv,t,dtype=torch.bfloat16))
        def view(x):
            if case=="strided":
                return torch.stack((x,x),2).npu()[:,:,0][None]
            return x.npu()[None]
        args=[view(x) for x in raw]
        options=dict(scale=1.)
    else:
        torch.manual_seed(612+pe)
        torch.npu.manual_seed(612+pe)
        args=[torch.empty(1,d,t,128,dtype=torch.bfloat16,device="npu").normal_() for d in (h,h,hv,hv)]
        args.append(torch.empty(1,hv,t,dtype=torch.bfloat16,device="npu").normal_())
        options=dict(A_log=torch.zeros(hv,device="npu"),safe_gate=True,lower_bound=-5.,
                     use_gate_in_kernel=True,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True)
    def state(j,u):
        x=torch.zeros(hv,128,128)
        if u>edges[j]:x[:,0]=val(torch.tensor([u-1]))[0]
        return x.transpose(-1,-2) if vk else x
    def check(y,label,exp):
        got=getattr(y,label).cpu()
        if got.dtype!=exp.dtype or not torch.equal(got,exp):
            torch.save(dict(actual=got,expected=exp),f"{pe}_{part}_{case}_{policy}_{label}.pt")
            raise AssertionError((pe,label,got.shape,exp.shape))
    for policy in ("plain","final","h","recompute","both","full","h","plain") if verify else ("plain","final","h","recompute","both","full"):
        train=policy in ("recompute","both","full")
        save_h=policy in ("h","both","full")
        final=policy=="final" or (verify and policy!="plain")
        args[0].requires_grad_(train)
        kwargs=dict(layout="BNSD",cp_context=ctx,output_final_state=final,state_v_first=vk,
                    disable_recompute=policy=="full",return_intermediate_states=policy in ("h","both"),**options)
        torch.npu.synchronize()
        initial=torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        for step in range(1 if verify else 4):
            barrier(stream)
            y=flash_kda_cp(*args,**kwargs)
            torch.npu.synchronize()
            s.check_completion()
            peak=torch.npu.max_memory_allocated()-initial
            if verify:
                check(y,"out",val(idx)[None])
                if final:check(y,"final_state",torch.stack([state(j,b) for j,a,b in spans]))
                if save_h:check(y,"h",torch.stack([state(j,a) for j,a,b in tiles]).bfloat16())
                if train:
                    check(y,"H0",torch.stack([state(j,a) for j,a,b in (spans if zig else spans[:1])]))
                    if policy=="full":
                        prev=val(idx-1)
                        prev[torch.isin(idx,torch.tensor(edges))]=0
                        check(y,"v_new",(val(idx)-prev).transpose(0,1)[None])
                evidence={name:fingerprint(x.cpu()) for name,x in y._asdict().items() if x is not None}
            else:evidence={}
            print("ROUTE",json.dumps([part,t,hv,case,policy,step,peak,evidence]))
            del y


def run(s,pe,stream,mode):
    p=s.world_size
    forced={"d":2,"m":3,"s":0,"a":0,"c":0}[mode[2]]
    if mode[1]!="4":configure(s,forced)
    verify=mode[0]=="v"
    for part in ("contiguous","zigzag"):
        if verify:
            if mode[2]=="m":
                shapes=[(130,8,"dense"),(514,16,"split"),(2048,16,"dense")]
            elif mode[2]=="s":
                shapes=[(2050,4,"dense"),(4096,2,"packed"),(2048,4,"split")]
            elif mode[2]=="d":
                shapes=[(130,4,"dense"),(258,4,"mixed"),(2048,4,"dense"),(260,4,"dynamic")]
                if p==2:shapes+=[(20738,2,"strided")]
            else:shapes=[(2048,4,"dense"),(130,8,"dense"),(2048,16,"dense"),(258,4,"mixed"),(260,4,"dynamic")]
        else:
            shapes=[(2048,h,"dense") for h in (4,16,24)]
        for t,hv,case in shapes:exercise(s,pe,part,t,hv,case,stream,verify)
    print("PERF_OK",pe)


def numeric(s,mode):
    p,r=s.world_size,s.rank
    protocol={"d":2,"m":3,"s":0,"a":0}[mode[2]]
    if mode[1]!="4":configure(s,protocol)
    hv=8 if mode[2]=="m" else 4
    ok=[]
    for z in (False,True):
        width=1024 if mode[2]=="s" else 65
        n=width*p*(1+z)
        test_cache_exact.check(s,p,r,width,z,[0,n],z,hv)
        if z:test_cache_exact.check(s,p,r,width,z,[0,n//2,n],not z,hv)
        for i,policy in enumerate(("plain","h","recompute","both","full")):
            tag=f"parallel_{mode[2]}_{int(z)}_{policy}"
            ok.append(test_cache.sample(s,tag,width,z,policy,i!=1,i!=2,True,bool(i%2)^z,
                                        ("TND","NTD","BSND","BNSD","BSND")[i],hv))
    assert all(ok)
    print("ACCURACY_OK",r)


def handoff(s):
    """Feed the first call's final state to a read-only continuation."""
    for part in ("contiguous","zigzag"):
        for hv,t in ((4,2048),(8,130)):
            ctx=build_flash_kda_cp_context([0,t*s.world_size],session=s,partition_layout=part)
            q=torch.zeros(1,2,t,128,dtype=torch.bfloat16)
            q[...,0]=1
            q=q.npu()
            v=torch.full((1,hv,t,128),7,dtype=torch.bfloat16).npu()
            g=torch.zeros((1,hv,t,128),dtype=torch.bfloat16).npu()
            beta=torch.ones(1,hv,t,dtype=torch.bfloat16)
            vk=part=="zigzag"
            kw=dict(layout="BNSD",cp_context=ctx,scale=1.,state_v_first=vk,output_final_state=True)
            y=flash_kda_cp(q,q,v,g,beta.npu(),**kw)
            # The dense terminal state is identical on every rank for this stream.
            seed=y.final_state[-1:]
            for active in (True,False,True):
                initial=seed if active else torch.full(seed.shape,float("nan")).npu()
                mask=torch.tensor([active]).npu()
                z=flash_kda_cp(q.detach().requires_grad_(),q,v,g,torch.zeros_like(beta).npu(),
                               initial_state=initial,has_initial_state=mask,disable_recompute=True,**kw)
                s.check_completion()
                expected=seed.cpu() if active else torch.zeros_like(seed.cpu())
                want={"out":torch.full(z.out.shape,7 if active else 0,dtype=torch.bfloat16),
                      "v_new":torch.zeros(z.v_new.shape,dtype=torch.bfloat16)}
                for name in ("H0","h","final_state"):
                    val=getattr(z,name)
                    want[name]=expected.expand(val.shape).to(val.dtype)
                for name,exp in want.items():
                    got=getattr(z,name).cpu()
                    if not torch.equal(got,exp):
                        torch.save(dict(actual=got,expected=exp),f'handoff_{s.rank}_{name}.pt')
                        raise AssertionError((part,hv,name))
                print("HANDOFF",part,hv,active)


def cross_numeric(session):
    success = []
    for zig in (False, True):
        for i, mode in enumerate(("h", "recompute", "both", "full")):
            hv = 4 if i < 2 else 8
            tag = f"parallel_cross_{int(zig)}_{mode}"
            success.append(test_cache.sample(
                session, tag, 3, zig, mode, i != 1, i != 2, True, zig,
                ("BNSD", "NTD", "TND", "BSND")[i], hv))
    assert all(success)
    print("ACCURACY_OK", session.rank)
