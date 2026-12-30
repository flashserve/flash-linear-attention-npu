# SPDX-License-Identifier: BSD-3-Clause
"""One process per physical endpoint, bound to a persistent CP session."""
import ctypes
import json
import os
from pathlib import Path
import sys
import torch
import torch_npu
from test_extended import FlashKdaCpSession, build_flash_kda_cp_context, flash_kda_cp
from kcp_l1_math import NAMES, FP32, fields, generate, pieces, digest


def run(s,c):
    raw,kwargs,sig=generate(c)
    segments=pieces(c)[s.rank]
    idx=torch.cat([torch.arange(a,b) for a,b,_ in segments])
    ctx=build_flash_kda_cp_context(c['edges'],session=s,partition_layout=c['partition'])
    m=ctx.metadata
    assert tuple(m.local_seg_seq_ids)==tuple(i for a,b,i in segments)
    assert m.num_chunks==sum((b-a+63)//64 for a,b,_ in segments)
    args=[]
    for x in raw:
        x=x[idx]
        if c['layout'] in ('BNSD','NTD'):
            x=x.transpose(0,1)
        if c['layout'].startswith('B'):
            x=x[None]
        if c['strided']:
            x=torch.stack((torch.zeros_like(x),x),dim=-1).contiguous().npu()[...,1]
        else:
            x=x.contiguous().npu()
        args.append(x)
    args[0].requires_grad_(c['mode'] in ('full','both','recompute'))
    kw={k:v.npu() for k,v in kwargs.items()}
    tensors=args+list(kw.values())
    pre=[digest(x) for x in tensors]
    kw.update(cp_context=ctx,layout=c['layout'],scale=c['scale'],state_v_first=c['vk'],
              output_final_state=c['mode']!='plain',disable_recompute=c['mode']=='full',
              return_intermediate_states=c['mode'] in ('h','both'),use_gate_in_kernel=c['gate']!='external',
              safe_gate=c['gate']=='safe',lower_bound=c['bound'] if c['gate']=='safe' else None,
              use_qk_l2norm_in_kernel=c['norm'],use_beta_sigmoid_in_kernel=c['sigmoid'])
    alloc=torch.Tensor.new_empty
    stream=ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    barrier=s._lib.aclshmemx_barrier_all_on_stream
    barrier.argtypes=[ctypes.c_void_p]
    barrier.restype=None
    rounds=int(os.environ.get('KCP_ROUNDS','50'))
    differences=set()
    expected=fields(c)
    for j in range(rounds):
        touched=set()
        def init(self,*a,**k):
            t=alloc(self,*a,**k)
            if t.device.type=='npu' and t.numel() and t.is_floating_point():
                t.fill_(-71.5 if j%2 else float('nan'))
                torch.npu.synchronize()
                touched.add(t.data_ptr())
            return t
        barrier(stream)
        torch.Tensor.new_empty=init
        try:
            y=flash_kda_cp(*args,**kw)
        finally:
            torch.Tensor.new_empty=alloc
        torch.npu.synchronize()
        s.check_completion()
        assert tuple(y._fields)==tuple(NAMES)
        out={k:v for k,v in y._asdict().items() if v is not None}
        assert list(out)==expected
        assert all(v.data_ptr() in touched and v.is_contiguous() and
                   v.dtype==(torch.float32 if name in FP32 else torch.bfloat16) for name,v in out.items())
        buf={name:x.detach().cpu() for name,x in out.items()}
        if not j:
            first=buf
        else:
            for name,x in buf.items():
                if not torch.equal(first[name].view(torch.int16 if x.element_size()==2 else torch.int32),
                                   x.view(torch.int16 if x.element_size()==2 else torch.int32)):
                    if not differences:
                        torch.save(buf,f"unstable_{c['case_id']}_{s.rank}_{j}.pt")
                    differences.add(name)
        del out,y
    tail_errors={}
    for name in ('aqk','akk'):
        if name not in first:
            continue
        pos=0
        for a,b,_ in segments:
            for j in range(a,b,64):
                n=min(64,b-j)
                nbad=int(first[name][:,:,pos:pos+n,n:].count_nonzero())
                if nbad:
                    tail_errors[name]=tail_errors.get(name,0)+nbad
                pos+=n
    assert pre==[digest(x) for x in tensors], 'input modified'
    return dict(rank=s.rank,iterations=rounds,differences=sorted(differences),signature=sig,
                tail_errors=tail_errors,outputs=first,segments=m.num_segments,chunks=m.num_chunks)


def main():
    pe,p,pipe=map(int,sys.argv[1:])
    torch.set_num_threads(1)
    torch.npu.set_device(pe)
    log=Path.cwd()/f'shmem{pe}'
    log.mkdir(exist_ok=True)
    os.environ.update(SHMEM_LOG_PATH=str(log),SHMEM_LOG_LEVEL='WARN')
    topology=tuple(i^1 for i in range(p)),(0,)*p
    with FlashKdaCpSession(None,pe^1,p,p,128,None,False,os.environ['BOOTSTRAP'],topology) as s:
        for line in sys.stdin:
            cfg=json.loads(line)
            assert cfg['cp']==p
            result=run(s,cfg)
            torch.save(result,f'rank_{pe}.pt')
            os.write(pipe,b'1')


if __name__=='__main__':
    main()
