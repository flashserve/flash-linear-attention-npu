import importlib.metadata
"""Check V6 vector erase/write RHS and Qg/Kg with actual captured Stage0 inputs."""
import argparse,json,math,os,sys
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_name, storage_tolerance, storage_dim
from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_l1 import json_value
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory;D=storage_dim(d)
B,H,N,S,norm,gate,safe,exp,stop,ncu,*cu=map(int,(d/'meta.txt').read_text().split());assert stop>=6
tr=json.loads((d/'trace_report.json').read_text());raw=(d/'workspace_dut.bin').read_bytes();inputs=torch.load(d/'inputs.pt',weights_only=True)
chunks=[(0,o,min(o+64,b)) for a,b in zip(cu,cu[1:]) for o in range(a,b,64)] if cu else [(b,o,min(o+64,S)) for b in range(B) for o in range(0,S,64)]
def binary(name,shape,bf=False):
 t=torch.from_numpy(np.fromfile(d/(name+'_dut.bin'),dtype=np.uint16 if bf else np.float32));return (t.view(storage_dtype(d)).float() if bf else t).reshape(shape)
g=binary('gk',(B,N,S,D));q=binary('q_hat',(B,H,S,D),True);k=binary('k_hat',(B,H,S,D),True)
out={n:binary(n,(B,N,S,D),True) for n in ('qg','kg','qg_scaled')};parts={n:{k:[] for k in ('dut','gt','bench')} for n in ('erase_rhs','write_rhs','qg','kg','qg_scaled')}
for r in tr['records']:
 idx=r['task']*2+r['aiv'];b,begin,end=chunks[r['chunk']];m=end-begin;head=(r['task']%((N+1)//2))*2+r['aiv'];qh=head//(N//H)
 base=tr['trace_base_bytes']+tr['total_work']*(512+2*0x24000+2*0x5000+2*0x7000+2*0x1000)+idx*0x10000
 rhs=torch.from_numpy(np.frombuffer(raw[base:base+0x10000],dtype=np.float32).copy()).reshape(2,64,128)
 assert torch.count_nonzero(rhs[:,:,D:])==0,'RHS padded channels not zero'
 rhs=rhs[:,:,:D]
 rows=64 if m>32 else 32;assert torch.count_nonzero(rhs[:,m:rows])==0,'RHS tail not zero'
 parts['erase_rhs']['dut'].append(rhs[0,:m].reshape(-1));parts['write_rhs']['dut'].append(rhs[1,:m].reshape(-1))
 for n in out:parts[n]['dut'].append(out[n][b,head,begin:end].reshape(-1))
 for label,dtype in (('gt',torch.float64),('bench',torch.float32)):
  gg=g[b,head,begin:end].to(dtype);qq=q[b,qh,begin:end].to(dtype);kk=k[b,qh,begin:end].to(dtype)
  def E(x):return (x.clamp(-80 if exp else -80*math.log(2),80 if exp else 80*math.log(2))*(math.log(2) if exp else 1)).exp()
  factor=E(gg);qg=qq*factor;kg=kk*E(gg[-1]-gg)
  erase=(kk*inputs['b_gate'][b,head,begin:end].to(dtype))*factor
  write=inputs['v'][b,head,begin:end].to(dtype)*inputs['w_gate'][b,head,begin:end].to(dtype)
  scaled=qg.to(storage_dtype(d)).to(dtype)*torch.tensor(D**-.5,dtype=torch.float32).to(dtype)
  for n,t in (('erase_rhs',erase),('write_rhs',write),('qg',qg),('kg',kg),('qg_scaled',scaled)):
   parts[n][label].append((t.to(storage_dtype(d)).float() if label=='bench' and n in out else t).reshape(-1))
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare_stage6','full_forward_acceptance':False,'truth_scope':'FP64/FP32 vector arithmetic from captured S0 qhat/khat/gk; S0 separately checked','checks':{}};ok=True
for name,group in parts.items():
 t={k:torch.cat(v) for k,v in group.items()};bf=name in out;rtol,atol=storage_tolerance(d) if bf else (1e-5,1e-6)
 cfg,_=resolve_dual_config(level='L1',dtype=storage_name(d) if bf else 'float32');res=DualBenchmarkValidator(cfg).compare(t['dut'].numpy(),t['gt'].numpy(),t['bench'].numpy())
 mixed=torch.allclose(t['dut'].double(),t['gt'],rtol=rtol,atol=atol);ok &= bool(res['success'])
 report['checks'][name]=dict(mixed_pass=mixed,rtol=rtol,atol=atol,ct_l1_success=bool(res['success']),max_abs_error=float((t['dut']-t['gt']).abs().max()),ct_result=res)
report['acceptance']='CT0.6.1 L1; mixed tolerance diagnostic only';report['success']=bool(ok);(d/'stage6_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n');print({k:{n:v[n] for n in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()});raise SystemExit(0 if ok else 1)
