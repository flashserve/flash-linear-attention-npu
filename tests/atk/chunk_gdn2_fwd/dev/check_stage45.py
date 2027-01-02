import importlib.metadata
"""Check C4 T=B@X0, C5=-X1@T and complete GDN2 inverse."""
import argparse,json,os,sys
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_name, storage_tolerance
from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_l1 import json_value
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory
B,H,N,S,norm,gate,safe,exp,stop,ncu,*cu=map(int,(d/'meta.txt').read_text().split());assert stop>=5
tr=json.loads((d/'trace_report.json').read_text());raw=(d/'workspace_dut.bin').read_bytes()
chunks=[(0,o,min(o+64,b)) for a,b in zip(cu,cu[1:]) for o in range(a,b,64)] if cu else [(b,o,min(o+64,S)) for b in range(B) for o in range(0,S,64)]
def read(off,sz):return torch.from_numpy(np.frombuffer(raw[off:off+sz],dtype=np.float32).copy())
def inv32(l):
 x=torch.eye(l.shape[0]);
 for k in range(l.shape[0]-1):x[k+1:]-=l[k+1:,k,None]*x[k:k+1]
 return x
parts={n:{k:[] for k in ('dut','gt','bench')} for n in ('T','lower_left','Akk_fp32','Akk_public')}
public=torch.from_numpy(np.fromfile(d/'akk_dut.bin',dtype=np.uint16)).view(storage_dtype(d)).float().reshape(B,N,S,64)
for r in tr['records']:
 idx=r['task']*2+r['aiv'];b,begin,end=chunks[r['chunk']];m=end-begin;head=(r['task']%((N+1)//2))*2+r['aiv']
 base=tr['trace_base_bytes']+tr['total_work']*(512+2*0x24000)
 score=read(base+idx*0x5000,0x5000);l=torch.zeros(m,m)
 for band in range((m+15)//16):
  n=16*(band+1);rows=min(16,m-16*band);off=256*band*(band+1)
  mat=score[off:off+2*rows*n].reshape(2*rows,n);l[band*16:band*16+rows,:min(n,m)]=mat[rows:,:min(n,m)]
 l=l.tril(-1);debugbase=base+tr['total_work']*2*0x5000
 debug=read(debugbase+idx*0x7000,0x7000);x0=debug[:1024].reshape(32,32);neg=debug[1024:2048].reshape(32,32);bb=debug[2048:3072].reshape(32,32)
 actual=debug[3072:].reshape(64,64)[:m,:m]
 gt=torch.linalg.solve_triangular(torch.eye(m,dtype=torch.float64)+l.double(),torch.eye(m,dtype=torch.float64),upper=False,unitriangular=True)
 leaf0=inv32(l[:min(m,32),:min(m,32)]);benchmark=torch.zeros(m,m);benchmark[:min(m,32),:min(m,32)]=leaf0
 if m>32:
  tbase=debugbase+tr['total_work']*2*0x7000;tt=read(tbase+idx*0x1000,0x1000).reshape(32,32)
  parts['T']['dut'].append(tt.flatten());parts['T']['gt'].append((bb.double()@x0.double()).flatten());parts['T']['bench'].append((bb@x0).flatten())
  bot=actual[32:,:32];parts['lower_left']['dut'].append(bot.flatten());parts['lower_left']['gt'].append((neg[:m-32].double()@tt.double()).flatten());parts['lower_left']['bench'].append((neg[:m-32]@tt).flatten())
  leaf1=inv32(l[32:,32:]);benchmark[32:,32:]=leaf1;benchmark[32:,:32]=-leaf1@(l[32:,:32]@leaf0)
 for name,value in (('Akk_fp32',actual),('Akk_public',public[b,head,begin:end,:m])):
  parts[name]['dut'].append(value.flatten());parts[name]['gt'].append(gt.flatten());parts[name]['bench'].append((benchmark.to(storage_dtype(d)).float() if name=='Akk_public' else benchmark).flatten())
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare_stage45','full_forward_acceptance':False,'truth_scope':'FP64 full triangular solve from captured valid C2; T/C5 additionally use captured leaf operands','checks':{}};ok=True
for name,group in parts.items():
 if not group['dut']:continue
 t={k:torch.cat(v) for k,v in group.items()};bf=name=='Akk_public';rtol,atol=storage_tolerance(d) if bf else (1e-5,1e-6)
 cfg,_=resolve_dual_config(level='L1',dtype=storage_name(d) if bf else 'float32');res=DualBenchmarkValidator(cfg).compare(t['dut'].numpy(),t['gt'].numpy(),t['bench'].numpy())
 mixed=torch.allclose(t['dut'].double(),t['gt'],rtol=rtol,atol=atol);ok &= bool(res['success'])
 report['checks'][name]=dict(mixed_pass=mixed,rtol=rtol,atol=atol,ct_l1_success=bool(res['success']),max_abs_error=float((t['dut']-t['gt']).abs().max()),ct_result=res)
report['acceptance']='CT0.6.1 L1; mixed tolerance diagnostic only';report['success']=bool(ok);(d/'stage45_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n');print({k:{n:v[n] for n in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()});raise SystemExit(0 if ok else 1)
