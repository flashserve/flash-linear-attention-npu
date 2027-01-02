"""Check actual Prepare W/U from independently captured FP32 inverse and two vector RHS."""
import importlib.metadata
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
B,H,N,S,norm,gate,safe,exp,stop,ncu,*cu=map(int,(d/'meta.txt').read_text().split());assert stop==8
tr=json.loads((d/'trace_report.json').read_text());raw=(d/'workspace_dut.bin').read_bytes()
chunks=[(0,o,min(o+64,b)) for a,b in zip(cu,cu[1:]) for o in range(a,b,64)] if cu else [(b,o,min(o+64,S)) for b in range(B) for o in range(0,S,64)]
def read(off,sz):return torch.from_numpy(np.frombuffer(raw[off:off+sz],dtype=np.float32).copy())
outputs={n:torch.from_numpy(np.fromfile(d/(n+'_dut.bin'),dtype=np.uint16)).view(storage_dtype(d)).float().reshape(B,N,S,D) for n in ('w','u')}
parts={n:{k:[] for k in ('dut','gt','bench')} for n in outputs}
for r in tr['records']:
 idx=r['task']*2+r['aiv'];b,begin,end=chunks[r['chunk']];m=end-begin;head=(r['task']%((N+1)//2))*2+r['aiv']
 invbase=tr['trace_base_bytes']+tr['total_work']*(512+2*0x24000+2*0x5000)+idx*0x7000+0x3000
 inverse=read(invbase,0x4000).reshape(64,64)[:m,:m]
 rhsbase=tr['trace_base_bytes']+tr['total_work']*(512+2*0x24000+2*0x5000+2*0x7000+2*0x1000)+idx*0x10000
 rhs=read(rhsbase,0x10000).reshape(2,64,128)
 assert torch.count_nonzero(rhs[:,:,D:])==0,'RHS padded channels not zero'
 rhs=rhs[:,:,:D]
 for i,n in enumerate(('w','u')):
  parts[n]['dut'].append(outputs[n][b,head,begin:end].flatten());parts[n]['gt'].append((inverse.double()@rhs[i,:m].double()).flatten());parts[n]['bench'].append((inverse@rhs[i,:m]).to(storage_dtype(d)).float().flatten())
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare_stage7','full_forward_acceptance':False,'truth_scope':'FP64/FP32 GEMM from captured FP32 inverse/RHS; prior stages separately checked','checks':{}};ok=True
for name,group in parts.items():
 t={k:torch.cat(v) for k,v in group.items()};cfg,_=resolve_dual_config(level='L1',dtype=storage_name(d));res=DualBenchmarkValidator(cfg).compare(t['dut'].numpy(),t['gt'].numpy(),t['bench'].numpy())
 mixed=torch.allclose(t['dut'].double(),t['gt'],rtol=storage_tolerance(d)[0],atol=storage_tolerance(d)[1]);ok &= bool(res['success'])
 report['checks'][name]=dict(mixed_pass=mixed,rtol=storage_tolerance(d)[0],atol=storage_tolerance(d)[1],ct_l1_success=bool(res['success']),max_abs_error=float((t['dut']-t['gt']).abs().max()),ct_result=res)
report['acceptance']='CT0.6.1 L1; mixed tolerance diagnostic only';report['success']=bool(ok);(d/'stage7_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n');print({k:{n:v[n] for n in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()});raise SystemExit(0 if ok else 1)
