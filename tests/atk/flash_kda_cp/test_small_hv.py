# SPDX-License-Identifier: BSD-3-Clause
"""A3 small-HV checks. Launch one worker per PE with the session environment."""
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

def cases(p, suite):
    if suite.startswith('public'):
        hv=int(suite.split('_')[1])
        for w in (33, 512, 2048):
            yield 'longcarry',w,1,hv,[0,2*w*p]
            yield 'dense',w,hv,hv,[0,2*w*p]
        return
    if suite.startswith('cross'):
        for hv in (1,2,3,4,6,8,10,11,12,13,16,17,19,20,21,23,24,25,33,65,127):
            for w in (257,1024):
                yield 'longcarry',w,1,hv,[0,2*w*p]
            w=512
            yield 'turn',w,1,hv,[0,p*w-w//2,p*w+w//2,2*p*w]
            yield 'packed',w,1,hv,[i*w for i in range(2*p+1)]
        yield 'random',128,1,3,[0,p*256]
        return
    if suite.startswith('edge'):
        for hv in (1,3,8,12):
            for w in (4097, 5120, 5121, 8193, 10240, 10241):
                yield 'longcarry',w,1,hv,[0,2*w*p]
        for hv in (1,3,8):
            w=4096
            yield 'pieces',w,1,hv,[i*1024 for i in range(8*p+1)]
            yield 'zigturn',w,1,hv,[0,1024,p*w-1024,p*w+1024,2*p*w]
        return
    if suite.startswith('cuts'):
        for hv in (1,3,4,8,12):
            for w in (511, 512, 777, 1024, 1025, 2049):
                end=2*w*p
                yield 'dense',w,1,hv,[0,end]
                yield 'boundary',w,1,hv,[0,w*p,end]
                yield 'shorts',w,1,hv,[i*w for i in range(2*p+1)]
                if w>1000: yield 'twocuts',w,1,hv,[0,w//2,end-w//2,end]
            if p<=4: yield 'random',545,1,hv,[0,545*2*p]
        return
    if suite.startswith('split'):
        for hv in (1,2,3,4,6,8,10,12):
            for w in [64,128,257,512,1024,2048,4096]:
                yield 'longcarry',w,1,hv,[0,2*p*w]
                if w in (128,1024):
                    yield 'dense',w,hv,hv,[0,2*p*w]
            if hv in (1,4,8):
                yield 'random',128,1,hv,[0,256*p]
                if p==2: yield 'random',1024,1,hv,[0,2048*p]
        return
    if suite.startswith('sweep'):
        heads=range(1,129)
    elif suite.startswith('smoke'):
        heads=[1,3,8,12,16,17,20,23,25,33,65,127]
    else:
        heads=[1,2,3,4,5,6,7,8,10,12,14,16,17,19,20,22,23,25,31,33,40,65,127,128]
    for hv in heads:
        h=next(d for d in [8,4,3,2,1] if hv%d==0)
        w=[1,17,31,32,33,63,64,65,97,129][hv%10]
        n=2*w*p
        yield 'dense',w,h,hv,[0,n]
        if not suite.startswith('sweep'):
            mid=p*w
            yield 'bridge',w,h,hv,sorted(set([0,max(1,w-1),w+1,mid-1,mid,mid+1,n-1,n]))
    if suite.startswith('sweep'): return
    for hv in (1,4,8,12,16):
        w=1024
        yield 'longcarry',w,1,hv,[0,2*p*w]
        yield 'packed',w,1,hv,[i*w//4 for i in range(8*p+1)]
    for hv in (1,3,8,16):
        yield 'random',33,min(hv,2) if hv%2==0 else 1,hv,[0,66*p]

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
    cap = int(sys.argv[2])
    rt=ctypes.CDLL("libascendcl.so")
    stream=ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    for typ in (102,201):
        count=ctypes.c_int64()
        assert rt.aclrtGetDeviceInfo(torch.npu.current_device(),typ,ctypes.byref(count))==0
        if not pe: print("RES",typ,count.value,flush=True)
    if cap:
        quota=cap if not ('mixed' in sys.argv[1] and pe) else 0
        if quota:
            for k,val in enumerate([quota,quota*2]):
                assert rt.aclrtSetStreamResLimit(stream,k,val)==0
                got=ctypes.c_uint32()
                assert rt.aclrtGetStreamResLimit(stream,k,ctypes.byref(got))==0 and got.value==val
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
    public = sys.argv[1].startswith('public')
    if public:
        import torch.distributed as dist
        from fla_npu.cp import create_flash_kda_cp_session
        dist.init_process_group("gloo")
        for bad in (0,129,True):
            try:
                create_flash_kda_cp_session(cp_group=dist.group.WORLD, num_heads=bad)
            except ValueError:
                continue
            raise AssertionError("invalid session capacity accepted")
        s=create_flash_kda_cp_session(cp_group=dist.group.WORLD, num_heads=int(sys.argv[1].split('_')[1]),
                                      local_world_size=width, strict_agree=True)
    else:
        s=FlashKdaCpSession(None,r,p,width,128,None,False,os.environ['BOOTSTRAP'])
    success=True
    try:
        assert 2<=p<=64
        jobs=cases(p,sys.argv[1])
        for tag,w,h,hv,edges in jobs:
            for layout in (['zigzag','contiguous','zigzag'] if tag=='bridge' else ['zigzag','contiguous']):
                idx=indices(p,r,w,layout)
                make=random_case if tag.startswith('random') else exact
                if not pe: print('CASE',hv,tag,layout,flush=True)
                batch,opt,gold=make(p,idx,w,h,hv,edges,**({'carry':True} if tag=='longcarry' else {}))
                ctx=build_flash_kda_cp_context(edges,session=s,partition_layout=layout)
                tensor_layout='TND' if 'tnd' in sys.argv[1] else 'NTD'
                if 'bsnd' in sys.argv[1]:
                    tensor_layout='BSND'
                args=[(x[None] if tensor_layout=='BSND' else x if tensor_layout=='TND'
                       else x.transpose(0,1).contiguous()).npu() for x in batch]
                out=[flash_kda_cp(*args,layout=tensor_layout,cp_context=ctx,**opt).out for _ in range(3)]
                outs=[x.cpu() for x in out]
                s.check_completion()
                stable=all(torch.equal(outs[0],z) for z in outs[1:])
                y=outs[0].squeeze(0) if tensor_layout=='BSND' else outs[0]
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
        if public:
            dist.destroy_process_group()
    if not success:
        raise AssertionError('Zigzag output validation failed')
    print('validated',pe,flush=True)
if __name__=='__main__':run()
