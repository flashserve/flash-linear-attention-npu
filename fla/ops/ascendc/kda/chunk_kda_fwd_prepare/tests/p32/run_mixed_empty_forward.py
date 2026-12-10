"""Mixed-empty public C64 reference, state bits, h axis and cache checks."""
import argparse
import ast
import hashlib
import json
import logging
from pathlib import Path
import runpy
import subprocess
import warnings
import fla_npu
import torch
import torch.nn.functional as F
import torch_npu
from fla_npu.ops.ascendc import npu_chunk_kda_fwd
from fla_npu.ops.ascendc._stable import _npu_chunk_kda_fwd_native

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--pairs',default='64:64');p.add_argument('--dtype',default='float16');p.add_argument('--export-h',action='store_true');p.add_argument('--slots',action='store_true');p.add_argument('--continue-on-failure',action='store_true');a=p.parse_args()
out=a.root/'f03-evidence';out.mkdir(exist_ok=True)
occupancy=subprocess.check_output(['npu-smi','info'],text=True)
assert all(f'No running processes found in NPU {d}' in occupancy for d in (0,1))
torch.set_num_threads(1);torch.npu.set_device(0);torch.manual_seed(20261207)
naive=runpy.run_path(str(a.root/'naive.py'))['naive_recurrent_kda']
ns=dict(torch=torch,warnings=warnings,logger=logging.getLogger('original'),FLA_CI_ENV=False)
tree=ast.parse((a.root/'testing.py').read_text())
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),str(a.root/'testing.py'),'exec'),ns)
rows=[];failures=[]
patterns=((0,1,0,63,0,1),(1,0,0,64,0),(0,1,63,64,65,0,0))
tag=a.dtype+('-h' if a.export_h else '')+('-guarded-slots' if a.slots else '')+'-'+a.pairs.replace(':','x').replace(',','_')
def compare(name,expected,actual):
    assert expected.shape==actual.shape,(name,expected.shape,actual.shape)
    ns['assert_close'](name,expected.cpu().float(),actual.cpu().float(),.005)
with torch.no_grad():
 for kd,vd in [tuple(map(int,pair.split(':'))) for pair in a.pairs.split(',')]:
  for lengths in patterns:
   total=sum(lengths);cu=[0]
   for length in lengths:cu.append(cu[-1]+length)
   h=3;dtype=getattr(torch,a.dtype)
   qc=torch.randn(1,total,h,kd,dtype=dtype);kc=torch.randn_like(qc);vc=torch.randn(1,total,h,vd,dtype=dtype)
   gc=torch.full(qc.shape,-.02,dtype=torch.float16);bc=torch.full(qc.shape[:-1],.25,dtype=torch.float16)
   h0c=torch.randn(len(lengths),h,kd,vd)*.05
   # Distinguish exact empty-state transfer from an Adds(0)/Cast round trip.
   h0c.view(torch.int32).reshape(len(lengths),-1)[:,:4]=torch.tensor([-2147483648,1,-2147483647,0],dtype=torch.int32)
   q,k,v,g,b=[t.squeeze(0).npu() for t in (qc,kc,vc,gc,bc)]
   dc=torch.tensor(cu,device='npu',dtype=torch.int32);cc=torch.tensor(cu,dtype=torch.int64)
   for initial in (False,True):
    h0=h0c.npu() if initial else None
    for ht in (False,True):
     refs=[];snapshots=[]
     for seq,(begin,end) in enumerate(zip(cu,cu[1:])):
      rq=F.normalize(qc[:,begin:end],p=2,dim=-1);rk=F.normalize(kc[:,begin:end],p=2,dim=-1)
      state=h0c[seq:seq+1].clone() if initial else torch.zeros(1,h,kd,vd)
      refs.append(naive(rq,rk,vc[:,begin:end],gc[:,begin:end],bc[:,begin:end],initial_state=state,output_final_state=True))
      for start in range(0,end-begin,64):
       snapshots.append(state[0].clone())
       _,state=naive(rq[:,start:start+64],rk[:,start:start+64],vc[:,begin+start:min(end,begin+start+64)],gc[:,begin+start:min(end,begin+start+64)],bc[:,begin+start:min(end,begin+start+64)],initial_state=state,output_final_state=True)
     expected_o=torch.cat([r[0] for r in refs],1).squeeze(0)
     expected_ht=torch.cat([r[1] for r in refs])
     expected_h=torch.stack(snapshots)
     for save in (False,True):
      opts=dict(layout='TND',initial_state=h0,output_final_state=ht,cu_seqlens=dc,cu_seqlens_cpu=cc,use_qk_l2norm_in_kernel=True,use_exp2=False,disable_recompute=save,return_intermediate_states=a.export_h and not save)
      slots=[];slot_guards=[]
      if a.slots:
       cache_dtype=torch.bfloat16 if dtype==torch.bfloat16 and kd==vd==128 else torch.float32
       for i in range(5):
        shape=(h,total,kd) if i<2 else (h,total)
        count=h*total*(kd if i<2 else 1)
        guard=torch.full((count+32,),71.25,device='npu',dtype=cache_dtype if i<2 else torch.float32)
        slot=guard[16:-16].view(shape);slot.fill_(float('nan'))
        slot_guards.append(guard);slots.append(slot)
       opts.update(dict(zip(('q_hat_out','k_hat_out','q_rstd_out','k_rstd_out','beta_eff_out'),slots)))
      row=dict(k=kd,v=vd,dtype=a.dtype,lengths=lengths,initial=initial,ht=ht,save=save,export_h=a.export_h,real_chunks=len(snapshots),canonical=[(seq,local) for seq,length in enumerate(lengths) for local in range((length+63)//64)])
      actual=None
      try:
       actual=npu_chunk_kda_fwd(q,k,v,g,b,**opts);torch.npu.synchronize()
       assert len(actual)==12 and actual[-1] is h0
       compare('o',expected_o,actual[0]);assert (actual[1] is None)==(not ht)
       if ht:
        compare('ht',expected_ht,actual[1])
        for seq,length in enumerate(lengths):
         if length==0:
          expected_bits=h0c[seq].view(torch.int32) if initial else torch.zeros(h,kd,vd,dtype=torch.int32)
          assert torch.equal(actual[1][seq].cpu().view(torch.int32),expected_bits),('empty-ht-raw-bits',seq)
        assert not initial or actual[1].data_ptr()!=h0.data_ptr()
       assert not initial or torch.equal(h0.cpu().view(torch.int32),h0c.view(torch.int32))
       assert (actual[10] is not None)==(save or a.export_h)
       if actual[10] is not None:compare('h-real-chunk-axis',expected_h,actual[10])
       for i in (5,6,7,8,9):assert (actual[i] is not None)==save
       if slots:
        qr=(qc.float().square().sum(-1)+1e-6).rsqrt();kr=(kc.float().square().sum(-1)+1e-6).rsqrt()
        slot_refs=[(qc.float()*qr[...,None]).squeeze(0).transpose(0,1),(kc.float()*kr[...,None]).squeeze(0).transpose(0,1),qr.squeeze(0).transpose(0,1),kr.squeeze(0).transpose(0,1),bc.float().squeeze(0).transpose(0,1)]
        for i,(ref,got) in enumerate(zip(slot_refs,slots)):compare('caller-slot'+str(i),ref,got)
       native=_npu_chunk_kda_fwd_native(q,k,v,g,b,**opts)
       for i,(ref,got) in enumerate(zip(native,actual)):
        assert (ref is None)==(got is None)
        if got is not None:compare('native-cache'+str(i),ref,got)
       for guard in slot_guards:
        assert bool((guard[:16]==71.25).all()) and bool((guard[-16:]==71.25).all())
       row['passed']=True
      except Exception as exc:
       row['passed']=False;row['error']=repr(exc)
       file=out/f'{tag}-failure-{len(failures)}.pt'
       torch.save(dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),g=g.cpu(),beta=b.cpu(),h0=h0c if initial else None,cu=cu,parameters=row,expected_o=expected_o,expected_ht=expected_ht,expected_h=expected_h,actual=tuple(t.cpu() if t is not None else None for t in actual) if actual is not None else None),file)
       row['failure_file']=str(file);row['sha256']=hashlib.sha256(file.read_bytes()).hexdigest();failures.append(row)
       # Preserve first failed route as a real failure, not a softened assertion.
       rows.append(row);(out/f'{tag}.json').write_text(json.dumps(dict(rows=rows,failures=failures,partial=True),indent=2))
       if not a.continue_on_failure:raise
       continue
      rows.append(row);(out/f'{tag}.json').write_text(json.dumps(dict(rows=rows,failures=failures,partial=True),indent=2))
(out/f'{tag}.json').write_text(json.dumps(dict(rows=rows,failures=failures,partial=False,ratio=.005,err_atol=1e-6,FLA_CI_ENV=False,occupancy_before=occupancy,occupancy_after=subprocess.check_output(['npu-smi','info'],text=True)),indent=2))
print(json.dumps(dict(cases=len(rows),failures=len(failures),passed=not failures,tag=tag)))
