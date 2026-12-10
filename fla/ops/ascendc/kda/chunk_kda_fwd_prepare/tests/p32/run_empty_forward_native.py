"""T0 native contract after shared validation, no relaxed numerical asserts."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import torch
import torch_npu
import fla_npu
from fla_npu.ops.ascendc import npu_chunk_kda_fwd

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
out=a.root/'f03-evidence/t0-native';out.mkdir(parents=True,exist_ok=True)
occupancy=subprocess.check_output(['npu-smi','info'],text=True)
assert all(f'No running processes found in NPU {d}' in occupancy for d in (0,1))
torch.npu.set_device(0);torch.set_num_threads(1);rows=[]
pairs=[(64,64)] if a.smoke else [(60,60),(64,64),(100,100),(128,128),(256,256),(64,32)]
for kd,vd in pairs:
 for dtype in ([torch.float16] if a.smoke else [torch.float16,torch.bfloat16,torch.float32]):
  for save in (False,True):
   for initial in (False,True):
    for ht in (False,True):
     h=3;n=3
     q=torch.empty(0,h,kd,device='npu',dtype=dtype);v=torch.empty(0,h,vd,device='npu',dtype=dtype)
     g=torch.empty_like(q,dtype=torch.float16);b=torch.empty(0,h,device='npu',dtype=torch.float16)
     h0=torch.randn(n,h,kd,vd)
     h0.view(torch.int32).flatten()[:4]=torch.tensor([-2147483648,1,-2147483647,0],dtype=torch.int32)
     hn=h0.npu() if initial else None
     opts=dict(layout='TND',cu_seqlens=[0]*(n+1),initial_state=hn,output_final_state=ht,disable_recompute=save)
     values=npu_chunk_kda_fwd(q,q,v,g,b,**opts);torch.npu.synchronize()
     assert len(values)==12 and values[-1] is hn
     cache=torch.bfloat16 if dtype==torch.bfloat16 and kd==vd==128 else torch.float32
     shapes=[(0,h,vd),(n,h,kd,vd),(h,0,kd),(h,0,64),(h,0,64),(h,0,kd),(h,0,vd),(h,0,kd),(h,0,kd),(h,0,vd),(0,h,kd,vd)]
     present=[True,ht,True,True,True,save,save,save,save,save,save]
     for i,t in enumerate(values[:-1]):
      assert (t is not None)==present[i],(i,kd,dtype)
      if t is None:continue
      assert tuple(t.shape)==shapes[i],(i,t.shape,shapes[i])
      assert t.dtype==(dtype if i==0 else torch.float32 if i in (1,2) else cache),(i,t.dtype,cache)
      if i!=1:assert t.numel()==0
     if ht:
      bits=values[1].cpu().view(torch.int32)
      assert torch.equal(bits,h0.view(torch.int32) if initial else torch.zeros_like(bits))
      assert not initial or values[1].data_ptr()!=hn.data_ptr()
     assert not initial or torch.equal(hn.cpu().view(torch.int32),h0.view(torch.int32))
     rows.append(dict(k=kd,v=vd,dtype=str(dtype),save=save,initial=initial,ht=ht,passed=True))
     (out/('smoke.json' if a.smoke else 'precision.json')).write_text(json.dumps(dict(rows=rows,partial=True),indent=2))

# Invalid values remain rejected even with no token payload.
reject=[]
cases=[('scale_nan',dict(scale=float('nan'))),('scale_overflow',dict(scale=1e300)),('lower_nan',dict(lower_bound=float('nan'))),('epsilon_zero',dict(epsilon=0)),('safe_invalid',dict(safe_gate=True,lower_bound=1)),('beta_flag',dict(allow_neg_eigval=True)),('h0_shape',dict(initial_state=torch.empty(2,h,kd,vd,device='npu'))),('cu_endpoint',dict(cu_seqlens=[0,0,1])),('slot_shape',dict(q_hat_out=torch.empty(h,1,kd,device='npu')))]
for name,change in cases:
 bad=dict(opts);bad.update(change)
 try:npu_chunk_kda_fwd(q,q,v,g,b,**bad);torch.npu.synchronize()
 except Exception as exc:reject.append(dict(name=name,rejected=True,error=repr(exc)))
 else:raise AssertionError(('invalid T0 accepted',name))
try:npu_chunk_kda_fwd(q.unsqueeze(0),q.unsqueeze(0),v.unsqueeze(0),g.unsqueeze(0),b.unsqueeze(0))
except Exception as exc:reject.append(dict(name='dense_T0',rejected=True,error=repr(exc)))
else:raise AssertionError('dense T0 unexpectedly accepted')
(out/('smoke.json' if a.smoke else 'precision.json')).write_text(json.dumps(dict(rows=rows,partial=False,reject=reject,occupancy_before=occupancy),indent=2))
print(json.dumps(dict(cases=len(rows),reject=len(reject),passed=True)))
