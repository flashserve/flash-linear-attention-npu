"""Mixed-empty queued and two-stream calls; guarded h0."""
import argparse,json,subprocess
from pathlib import Path
import torch,torch_npu,fla_npu
from fla_npu.ops.ascendc import npu_chunk_kda_fwd
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
state=subprocess.check_output(['npu-smi','info'],text=True)
assert all(f'No running processes found in NPU {d}' in state for d in (0,1))
torch.npu.set_device(0);torch.manual_seed(20261208);torch.set_num_threads(1)
cases=[]
for kd,vd,dtype in ((64,64,torch.float16),(128,128,torch.bfloat16),(256,256,torch.float16)):
 for variant,lengths in enumerate(((0,1,0,0,63,1,0),(1,0,0,64,0))):
  total=sum(lengths);h=3;cu=[0]
  for length in lengths:cu.append(cu[-1]+length)
  q=torch.randn(total,h,kd,device='npu',dtype=dtype);k=torch.randn_like(q);v=torch.randn(total,h,vd,device='npu',dtype=dtype)
  g=torch.full(q.shape,-.02,device='npu');b=torch.full(q.shape[:-1],.25,device='npu')
  guard=torch.full((len(lengths)*h*kd*vd+32,),71.25,device='npu');h0=guard[16:-16].view(len(lengths),h,kd,vd);h0.copy_(torch.randn_like(h0)*.05)
  bits=h0.cpu().view(torch.int32);bits.reshape(len(lengths),-1)[:,:4]=torch.tensor([-2147483648,1,-2147483647,0],dtype=torch.int32);h0.copy_(bits.view(torch.float32).npu())
  opts=dict(layout='TND',cu_seqlens=cu,initial_state=h0 if variant else None,output_final_state=True,disable_recompute=bool(variant),use_qk_l2norm_in_kernel=True,use_exp2=False)
  reference=npu_chunk_kda_fwd(q,k,v,g,b,**opts);torch.npu.synchronize()
  expected=tuple(t.cpu() if t is not None else None for t in reference)
  cases.append((q,k,v,g,b,opts,expected,guard.clone(),guard))
def launch(index):
 c=cases[index%len(cases)]
 return index%len(cases),npu_chunk_kda_fwd(*c[:5],**c[5])
def check(jobs):
 for index,values in jobs:
  c=cases[index]
  for expected,actual in zip(c[6],values):
   assert (expected is None)==(actual is None)
   if expected is not None:assert torch.equal(expected.view(torch.uint8),actual.cpu().view(torch.uint8))
 for c in cases:assert torch.equal(c[7].view(torch.uint8),c[8].view(torch.uint8))
queued=[launch(i) for i in range(100)];torch.npu.synchronize();check(queued);del queued
streams=[torch.npu.Stream(),torch.npu.Stream()];pending=[]
for i in range(100):
 for lane,stream in enumerate(streams):
  with torch.npu.stream(stream):pending.append(launch(i+lane))
torch.npu.synchronize();check(pending)
out=a.root/'f03-evidence/QUEUED.json';out.write_text(json.dumps(dict(passed=True,queued=100,two_stream_each=100,total=300,case_count=len(cases),raw_bit_comparison=True,h0_guard_words=16,workspace_canary='not claimed: public workspace is owned by Stable',occupancy_before=state,occupancy_after=subprocess.check_output(['npu-smi','info'],text=True)),indent=2))
print('PASS 300 queued/two-stream calls, all returned caches bitwise, guarded h0 unchanged')
