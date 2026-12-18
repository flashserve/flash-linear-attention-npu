import importlib.metadata
"""Compare actual C2 FP32 stacked MMAD with CPU using the same S1 FP32 operands."""
import argparse,json,os,sys
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_l1 import json_value
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory
B,H,N,S,norm,gate,safe,exp,stop,ncu,*cu=map(int,(d/'meta.txt').read_text().split());assert stop>=2
tr=json.loads((d/'trace_report.json').read_text());assert tr['success'];raw=(d/'workspace_dut.bin').read_bytes()
chunks=[(0,o,min(o+64,b)) for a,b in zip(cu,cu[1:]) for o in range(a,b,64)] if cu else [(b,o,min(o+64,S)) for b in range(B) for o in range(0,S,64)]
values={n:{k:[] for k in ('dut','gt','bench')} for n in ('raw_aqk','raw_akk')}
for r in tr['records']:
 idx=r['task']*2+r['aiv'];base=tr['trace_base_bytes']+tr['total_work']*512
 poff=base+idx*0x24000
 operands=torch.from_numpy(np.frombuffer(raw[poff:poff+0x24000],dtype=np.float32).copy())
 q,k=operands[:8192].reshape(64,128),operands[8192:16384].reshape(64,128)
 soff=base+tr['total_work']*2*0x24000+idx*0x5000
 scores=torch.from_numpy(np.frombuffer(raw[soff:soff+0x5000],dtype=np.float32).copy())
 _,begin,end=chunks[r['chunk']];m=end-begin;cursor=16384
 for band in range(4):
  n=(band+1)*16;size=n*128;right=operands[cursor:cursor+size].reshape(n,128);cursor+=size
  first=band*16;rows=min(16,m-first)
  if rows<=0:continue
  offset=256*band*(band+1);validcols=min(n,m)
  got=scores[offset:offset+2*rows*n].reshape(2*rows,n)
  for name,left,actual in (('raw_aqk',q[first:first+rows],got[:rows]),('raw_akk',k[first:first+rows],got[rows:])):
   # Upper causal triangle is discarded by V3; Akk's diagonal is also unused.
   mask=torch.arange(validcols)[None,:] <= torch.arange(first,first+rows)[:,None]
   if name=='raw_akk':mask &= torch.arange(validcols)[None,:] < torch.arange(first,first+rows)[:,None]
   values[name]['dut'].append(actual[:,:validcols][mask])
   for label,dtype in (('gt',torch.float64),('bench',torch.float32)):
    truth=left.to(dtype)@right[:validcols].to(dtype).T
    values[name][label].append(truth[mask])
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare_stage2','full_forward_acceptance':False,'truth_scope':'local Cube check using captured S1 FP32 operands; S0/S1 independently checked against CPU','valid_region':'Aqk j<=i; Akk j<i; upper causal triangle is discarded by Stage3', 'checks':{}}
ok=True
for name,parts in values.items():
 t={k:torch.cat(v) for k,v in parts.items()};cfg,_=resolve_dual_config(level='L1',dtype='float32')
 result=DualBenchmarkValidator(cfg).compare(t['dut'].numpy(),t['gt'].numpy(),t['bench'].numpy())
 mixed=torch.allclose(t['dut'].double(),t['gt'],rtol=1e-5,atol=1e-6)
 report['checks'][name]=dict(mixed_pass=mixed,rtol=1e-5,atol=1e-6,max_abs_error=float((t['dut']-t['gt']).abs().max()),ct_l1_success=bool(result['success']),ct_result=result)
 ok &= bool(result['success'])
 for label,tensor in t.items():torch.save(tensor,d/f'{name}_{label}.pt')
report['acceptance']='CT0.6.1 L1; mixed tolerance diagnostic only';report['success']=bool(ok);(d/'stage2_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n')
print({k:{n:v[n] for n in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()});raise SystemExit(0 if ok else 1)
