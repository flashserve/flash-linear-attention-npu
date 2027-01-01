# SPDX-License-Identifier: BSD-3-Clause
"""NPU Zigzag checks. Launch one worker per PE with the session environment."""
from pathlib import Path
import os, sys, types, json, math, ctypes
import torch
import torch_npu

root = Path(__file__).resolve().parents[3]
pkg = types.ModuleType("fla_npu")
pkg.__path__ = [str(root / 'torch_custom/fla_npu/fla_npu')]
sys.modules['fla_npu'] = pkg
from fla_npu.cp import build_flash_kda_cp_context, flash_kda_cp
from fla_npu.cp.session import FlashKdaCpSession
from fla_npu.cp import _native

def indices(p, r, w, layout):
    if layout == 'contiguous':
        return torch.arange(r * 2*w, (r+1) * 2*w)
    return torch.arange(2*p*w).reshape(2*p, w)[[r, -1-r]].flatten()

def cases(p):
    for tag, w, h, hv in [('dense',65,8,24),('private',31,8,32),('ends',64,5,40),
                           ('bridge',97,8,48),('turn',127,8,32),('odd',17,1,24),
                           ('long',1024,8,32),('waves',129,16,128)]:
        mid, n = p*w, 2*p*w
        e = [0,n]
        if tag == 'private': e = sorted(set([j*w+k for j in range(2*p) for k in (0,1,15)] + [n]))
        if tag == 'ends': e = [0,mid,n]
        if tag == 'bridge': e = sorted(set([0,w-1,w+2,mid-31,mid+3,n-13,n]))
        if tag == 'turn': e = [0,1,mid-1,mid+1,n-1,n]
        if tag == 'odd': e = [0,w-2,mid,mid+2,n]
        yield tag,w,h,hv,e

def exact(p, idx, w, h, hv, edges, carry=False):
    # For q=k=e0, g=0 and effective beta in {0,1}, S[0] is exactly the last
    # written row. Reconstruct that row in natural order *before* gathering.
    n = 2*p*w
    pos = torch.arange(n)
    write = (pos % 11 == 3) | (pos % w == w-1)
    if carry:
        write=(pos==1) | (pos==w*p+1)
    write[edges[:-1]] = False
    last = torch.where(write, pos, -1).cummax(0).values
    starts = torch.zeros(n, dtype=torch.long)
    starts[edges[:-1]] = torch.tensor(edges[:-1])
    last[last < starts.cummax(0).values] = -1
    def values(at):
        return (((at[:,None,None]*13 + torch.arange(hv)[None,:,None]*5 +
                  torch.arange(128)[None,None,:]) % 251)-125).bfloat16()
    q = torch.zeros(len(idx),h,128,dtype=torch.bfloat16)
    q[...,0] = 1
    v = values(idx)
    beta = write[idx,None].expand(-1,hv).contiguous().bfloat16()
    gold = values(last[idx])
    gold[last[idx]<0] = 0
    return (q,q.clone(),v,torch.zeros_like(v),beta),dict(scale=1.),gold

def random_case(p, idx, w, h, hv, edges):
    share = p > 4
    qheads, vheads = h, hv
    if share:
        h = hv = 1
    torch.manual_seed(419+p+w)
    q,k,v,g,b = [torch.randn(2*p*w,x,128,dtype=torch.bfloat16) for x in [h,h,hv,hv,hv]]
    b=b[:,:,0].contiguous()
    batch=tuple(x[idx] for x in (q,k,v,g,b))
    q,k=[torch.nn.functional.normalize(x.double(),dim=-1).repeat_interleave(hv//h,1) for x in (q,k)]
    g=(-5*g.double().sigmoid()).exp()
    b=b.double().sigmoid()
    out=torch.empty_like(v,dtype=torch.double)
    for a,z in zip(edges,edges[1:]):
        state=torch.zeros(hv,128,128,dtype=torch.double)
        for j in range(a,z):
            state.mul_(g[j,:,:,None])
            u=(v[j].double()-(state*k[j,:,:,None]).sum(1))*b[j,:,None]
            state.add_(k[j,:,:,None]*u[:,None,:])
            out[j]=(state*q[j,:,:,None]).sum(1)*(128**-.5)
    if share:
        batch=tuple(x.expand(-1,qheads if i<2 else vheads,*x.shape[2:]).contiguous()
                    for i,x in enumerate(batch))
        out=out.expand(-1,vheads,-1)
    return batch,dict(use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,
                      use_gate_in_kernel=True,safe_gate=True,lower_bound=-5.),out[idx]

def run():
    p=int(os.environ['WORLD_SIZE'])
    pe=int(os.environ['RANK'])
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    path=Path.cwd()/('shmem'+str(pe))
    path.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(path),SHMEM_LOG_LEVEL='WARN')
    perm='perm' in sys.argv[1]
    r=pe^1 if perm else pe
    width=min(16,p)
    if perm:
        # Supply a genuine nonidentity topology to the public native session.
        original=_native.library
        def mapped():
            lib=original()
            open_session=lib.FlashKdaCpOpen
            def open_with_pe(ptr,endpoint,stream):
                a=(_native.I*p)(*(i^1 for i in range(p)))
                hosts=(_native.I*p)(*(i//width for i in range(p)))
                topology=_native.Topology(p,r,a,hosts)
                return open_session(ctypes.byref(topology),endpoint,stream)
            lib.FlashKdaCpOpen=open_with_pe
            return lib
        _native.library=mapped
    s=FlashKdaCpSession(None,r,p,width,128,None,False,os.environ['BOOTSTRAP'])
    success=True
    try:
        jobs=list(cases(p))
        if p<=4: jobs.extend([('random'+t,w,h,hv,e) for t,w,h,hv,e in jobs[:4]])
        if p > 4:
            jobs.append(('randomMR',33,8,32,[0,66*p]))
            jobs.append(('randomIndependent',33,8,32,[0,33*p,66*p]))
        jobs.append(('longcarry',257,8,32,[0,p*514]))
        for tag,w,h,hv,edges in jobs:
            for layout in (['zigzag','contiguous','zigzag'] if tag in ('dense','bridge','ends') else ['zigzag']):
                idx=indices(p,r,w,layout)
                make=random_case if tag.startswith('random') else exact
                batch,opt,gold=make(p,idx,w,h,hv,edges,**({'carry':True} if tag=='longcarry' else {}))
                ctx=build_flash_kda_cp_context(edges,session=s,partition_layout=layout)
                tensor_layout='TND' if 'tnd' in sys.argv[1] else 'NTD'
                args=[(x if tensor_layout=='TND' else x.transpose(0,1).contiguous()).npu() for x in batch]
                out=[flash_kda_cp(*args,layout=tensor_layout,cp_context=ctx,**opt).out for _ in range(3)]
                outs=[x.cpu() for x in out]
                s.check_completion()
                y=outs[0]
                stable=all(torch.equal(y,z) for z in outs[1:])
                finite=bool(torch.isfinite(y).all())
                rel=float((y.double()-gold.double()).norm()/gold.double().norm().clamp_min(1e-40))
                # Random probes report the FP64 discrepancy separately, as in test_gva.
                valid=finite and stable and math.isfinite(rel) and (make is random_case or torch.equal(y,gold))
                if not valid:
                    success=False
                    torch.save(dict(actual=y,expected=gold,edges=edges),f'fail{pe}_{tag}_{layout}.pt')
                print('CHECK',json.dumps([pe,r,tag,layout,w,h,hv,stable,finite,valid,rel]),flush=True)
    finally:
        s.close()
    if not success:
        raise AssertionError('Zigzag output validation failed')
    print('validated',pe,flush=True)
if __name__=='__main__':run()
