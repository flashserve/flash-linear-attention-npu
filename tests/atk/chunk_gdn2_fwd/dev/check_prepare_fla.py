"""Genuine three-way Prepare output comparison: AscendC / CPU FP64 / fixed FLA on same inputs."""
import argparse,importlib.metadata,json,os,sys
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_name, storage_tolerance
from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_l1 import json_value
from cpu_reference import chunk_reference
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('reference',type=Path);a=p.parse_args();d=a.directory;ref=a.reference
r=json.loads((ref/'reference_report.json').read_text());assert r['fla_commit']=='b0de6fc886300ef99b019591cd67abca3f77527b'
x=torch.load(ref/'inputs.pt',weights_only=True)
saved=torch.load(d/'inputs.pt',weights_only=True)
for name in ('q','k','v'):
 assert torch.equal(saved[name],x[name].transpose(1,2).contiguous()),name
for name in ('g','b_gate','w_gate'):
 original=x[name].unsqueeze(0) if x['cu_seqlens'] else x[name]
 assert torch.equal(saved[name],original.transpose(1,2).float().contiguous()),name
for name in ('A_log','dt_bias'):
 if name in x:assert torch.equal(saved[name],x[name]),name
torch.set_num_threads(4);expected=chunk_reference(**x)
B,S,HK,K=x['q'].shape;N=x['v'].shape[2];cu=x['cu_seqlens'];bounds=cu or [i*S for i in range(B+1)]
meta=list(map(int,(d/'meta.txt').read_text().split()))
assert meta[:8]==[B,HK,N,S,int(x.get('use_qk_l2norm_in_kernel',False)),
                      int(x.get('use_gate_in_kernel',False)),int(x.get('safe_gate',False)),
                      int(x.get('use_exp2',True))],'Private Prepare attributes differ from reference'
assert meta[8] in (7,8) and meta[9]==len(cu or []) and meta[10:]==(cu or []),'Private Prepare sequence metadata differs'
mask=torch.zeros(B,N,S,64,dtype=torch.bool)
if cu:
 for a,b in zip(cu,cu[1:]):
  for t in range(a,b,64):m=min(64,b-t);mask[0,:,t:t+m,:m]=True
else:
 for batch in range(B):
  for t in range(0,S,64):m=min(64,S-t);mask[batch,:,t:t+m,:m]=True
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare','full_forward_acceptance':False,'fla_commit':r['fla_commit'],'acceptance':'CT0.6.1 L1 per user confirmation; mixed tolerance is diagnostic','checks':{}};ok=True
for name,slot in [('gk',2),('Aqk',3),('Akk',4),('w',5),('u',6),('qg',7),('kg',8)]:
 bf=name!='gk';raw=np.fromfile(d/(name.lower()+'_dut.bin'),dtype=np.uint16 if bf else np.float32)
 dut=torch.from_numpy(raw).view(storage_dtype(d)).float() if bf else torch.from_numpy(raw)
 gt=expected[slot];dut=dut.reshape(gt.shape)
 if name in ('Aqk','Akk'):dut,gt=dut[mask],gt[mask]
 bench=torch.load(ref/(name+'_fla.pt'),weights_only=True).float();assert dut.shape==gt.shape==bench.shape
 torch.save(dut,d/(name+'_dut.pt'));torch.save(gt,d/(name+'_gt.pt'));torch.save(bench,d/(name+'_fla.pt'))
 dtype=storage_name(d) if bf else 'float32';cfg,_=resolve_dual_config(level='L1',dtype=dtype);res=DualBenchmarkValidator(cfg).compare(dut.numpy(),gt.numpy(),bench.numpy())
 rtol,atol=storage_tolerance(d) if bf else (1e-5,1e-6);mixed=torch.allclose(dut.double(),gt,rtol=rtol,atol=atol);ok &= bool(res['success'])
 report['checks'][name]=dict(mixed_pass=mixed,rtol=rtol,atol=atol,ct_l1_success=bool(res['success']),max_abs_error=float((dut-gt).abs().max()),ct_result=res)
report['success']=bool(ok);(d/'prepare_fla_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n');print({k:{n:v[n] for n in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()});raise SystemExit(0 if ok else 1)
