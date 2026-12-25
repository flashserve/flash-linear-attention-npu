import importlib.metadata
"""Verify V3 causal scale/mask, erase-weighted block B, and 32x32 inverse leaves."""
import argparse,json,os,sys
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_name, storage_tolerance, storage_dim
from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_l1 import json_value
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory;D=storage_dim(d)
B,H,N,S,norm,gate,safe,exp,stop,ncu,*cu=map(int,(d/'meta.txt').read_text().split());assert stop>=3
tr=json.loads((d/'trace_report.json').read_text());raw=(d/'workspace_dut.bin').read_bytes()
chunks=[(0,o,min(o+64,b)) for a,b in zip(cu,cu[1:]) for o in range(a,b,64)] if cu else [(b,o,min(o+64,S)) for b in range(B) for o in range(0,S,64)]
def from_bytes(offset,bytes,dtype):
 t=torch.from_numpy(np.frombuffer(raw[offset:offset+bytes],dtype=np.uint16 if dtype=='bf16' else np.float32).copy())
 return t.view(storage_dtype(d)).float() if dtype=='bf16' else t

def leaf(l,dtype):
 n=l.shape[0];x=torch.eye(n,dtype=dtype)
 if dtype==torch.float64:return torch.linalg.solve_triangular(torch.eye(n,dtype=dtype)+l.double(),x,upper=False,unitriangular=True)
 for k in range(n-1):x[k+1:]-=l[k+1:,k,None].float()*x[k:k+1]
 return x

parts={n:{k:[] for k in ('dut','gt','bench')} for n in ('Aqk','Akk_leaf','X0','negX1','B','Akk_fp32_leaf')}
for r in tr['records']:
 idx=r['task']*2+r['aiv'];b,begin,end=chunks[r['chunk']];m=end-begin;head=(r['task']%((N+1)//2))*2+r['aiv']
 rawbase=tr['trace_base_bytes']+tr['total_work']*(512+2*0x24000)
 scores=from_bytes(rawbase+idx*0x5000,0x5000,'f32');qscore=torch.zeros(m,m);l=torch.zeros(m,m)
 for band in range((m+15)//16):
  rows=min(16,m-band*16);n=(band+1)*16;offset=256*band*(band+1)
  mat=scores[offset:offset+2*rows*n].reshape(2*rows,n);cols=min(n,m)
  qscore[band*16:band*16+rows,:cols]=mat[:rows,:cols]
  l[band*16:band*16+rows,:cols]=mat[rows:,:cols]
 l=l.tril(-1);n0=min(m,32);n1=max(m-32,0)
 debugbase=rawbase+tr['total_work']*2*0x5000+idx*0x7000;debug=from_bytes(debugbase,0x7000,'f32')
 current={'X0':debug[:1024].reshape(32,32),'negX1':debug[1024:2048].reshape(32,32),'B':debug[2048:3072].reshape(32,32),'Akk_fp32_leaf':debug[3072:].reshape(64,64)[:m,:m]}
 for name in ('Aqk','Akk_leaf'):
  tensor=torch.from_numpy(np.fromfile(d/('aqk_dut.bin' if name=='Aqk' else 'akk_dut.bin'),dtype=np.uint16)).view(storage_dtype(d)).float().reshape(B,N,S,64)
  current[name]=tensor[b,head,begin:end,:m]
  if name=='Aqk':assert torch.count_nonzero(tensor[b,head,begin:end].triu(1))==0,'Aqk causal mask corrupt'
 for label,dtype in (('gt',torch.float64),('bench',torch.float32)):
  x0=torch.zeros(32,32,dtype=dtype);x1=torch.zeros_like(x0);bb=torch.zeros_like(x0)
  x0[:n0,:n0]=leaf(l[:n0,:n0],dtype)
  if n1:x1[:n1,:n1]=leaf(l[32:,32:],dtype);bb[:n1]=l[32:,:32].to(dtype)
  akk=torch.zeros(m,m,dtype=dtype);akk[:n0,:n0]=x0[:n0,:n0]
  if n1:akk[32:,32:]=x1[:n1,:n1]
  aqk=(qscore.to(dtype)*torch.tensor(D**-.5,dtype=torch.float32).to(dtype)).tril()
  expected={'Aqk':aqk,'Akk_leaf':akk,'X0':x0,'negX1':-x1,'B':bb,'Akk_fp32_leaf':akk}
  for name,value in expected.items():
   mask=torch.ones_like(value,dtype=torch.bool)
   if name in ('Akk_leaf','Akk_fp32_leaf') and n1:mask[32:,:32]=False
   parts[name][label].append((value.to(storage_dtype(d)).float() if label=='bench' and name in ('Aqk','Akk_leaf') else value)[mask])
   if label=='gt':parts[name]['dut'].append(current[name][mask])
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare_stage3','full_forward_acceptance':False,'truth_scope':'CPU FP64 solve from captured C2 valid scores; CPU FP32 right-looking leaf bench; prior stages independently checked','checks':{}};ok=True
for name,group in parts.items():
 t={k:torch.cat(v).reshape(-1) for k,v in group.items()};bf=name in ('Aqk','Akk_leaf');rtol,atol=storage_tolerance(d) if bf else (1e-5,1e-6)
 cfg,_=resolve_dual_config(level='L1',dtype=storage_name(d) if bf else 'float32');res=DualBenchmarkValidator(cfg).compare(t['dut'].numpy(),t['gt'].numpy(),t['bench'].numpy())
 mixed=torch.allclose(t['dut'].double(),t['gt'],rtol=rtol,atol=atol);ok &= bool(res['success'])
 report['checks'][name]=dict(mixed_pass=mixed,rtol=rtol,atol=atol,ct_l1_success=bool(res['success']),max_abs_error=float((t['dut']-t['gt']).abs().max()),ct_result=res)
report['acceptance']='CT0.6.1 L1; mixed tolerance diagnostic only';report['success']=bool(ok);(d/'stage3_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n');print({k:{n:v[n] for n in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()});raise SystemExit(0 if ok else 1)
