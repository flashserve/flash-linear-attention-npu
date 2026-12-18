"""Full AscendC forward versus independent CPU FP64 and fixed FLA, same values."""
import argparse,hashlib,importlib.metadata,json,os,sys
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_name
from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cpu_reference import chunk_reference
from compare_l1 import json_value
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('reference',type=Path);p.add_argument('--dut-format',choices=['bin','pt'],default='bin');a=p.parse_args();d=a.directory;ref=a.reference
rr=json.loads((ref/'reference_report.json').read_text());assert rr['fla_commit']=='b0de6fc886300ef99b019591cd67abca3f77527b'
manifest=json.loads((d/'input_manifest.json').read_text());assert manifest['source_sha256']==hashlib.sha256((ref/'inputs.pt').read_bytes()).hexdigest()
x=torch.load(d/'inputs.pt',weights_only=True);source=torch.load(ref/'inputs.pt',weights_only=True);layout=x.get('layout','BSND');packed=layout in ['TND','NTD']
# Verify value identity independently of the materializer/manifest.
for name in ['q','k','v']:
 t=x[name]
 if layout=='BNSD':t=t.transpose(1,2)
 if layout=='TND':t=t.unsqueeze(0)
 if layout=='NTD':t=t.transpose(0,1).unsqueeze(0)
 assert torch.equal(t,source[name]),name
for name in ['g','b_gate','w_gate']:assert torch.equal(x[name],source[name]),name
if source['initial_state'] is None:assert x['initial_state'] is None
else:assert torch.equal(x['initial_state'],source['initial_state'])
for name in ['A_log','dt_bias']:
 if name in source:assert torch.equal(x[name],source[name]),name
for name,default in [('scale',source['q'].shape[-1]**-.5),('state_v_first',False),
                     ('use_gate_in_kernel',False),('safe_gate',False),
                     ('lower_bound',None),('use_qk_l2norm_in_kernel',False),
                     ('use_exp2',True)]:
 assert x.get(name,default)==source.get(name,default),name
if x.get('use_qk_l2norm_in_kernel',False):
 assert x.get('epsilon',1e-6)==source.get('epsilon',1e-6),'epsilon'
expected=chunk_reference(**x);B,S,N,K=source['v'].shape;cu=source['cu_seqlens']
mask=torch.zeros(B,N,S,64,dtype=torch.bool)
for batch,lo,hi in ([(0,a,b) for a,b in zip(cu,cu[1:])] if cu else [(i,0,S) for i in range(B)]):
 for begin in range(lo,hi,64):
  m=min(64,hi-begin);mask[batch,:,begin:begin+m,:m]=True
if packed:mask=mask.squeeze(0)
policy=json.loads((Path(__file__).parent/'forward_precision.json').read_text())
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_full_forward','scope':'single case forward; route and dtype recorded separately; not formal ATK acceptance','fla_commit':rr['fla_commit'],'layout':layout,'storage_dtype':storage_name(d),'acceptance':'CT0.6.1 L1 per user confirmation; mixed tolerance is diagnostic','checks':{}}
ok=True
names=['attn_out','final_state','gk','Aqk','Akk','w','u','qg','kg','v_new','h']
for i,name in enumerate(names):
 gt=expected[i];bf=name not in ['final_state','gk']
 if a.dut_format=='bin':
  raw=torch.from_numpy(np.fromfile(d/f'{name}_dut.bin',np.uint16 if bf else np.float32))
  actual=(raw.view(storage_dtype(d)).float() if bf else raw).reshape(gt.shape)
 else:actual=torch.load(d/f'{name}_dut.pt',weights_only=True).float();assert actual.shape==gt.shape
 bench=torch.load(ref/f'{name}_fla.pt',weights_only=True).float()
 if name in ['Aqk','Akk']:actual,gt=actual[mask],gt[mask]
 elif packed and name!='final_state':bench=bench.squeeze(0)
 assert actual.shape==gt.shape==bench.shape,(name,actual.shape,gt.shape,bench.shape)
 cfg,_=resolve_dual_config(level='L1',dtype=storage_name(d) if bf else 'float32');res=DualBenchmarkValidator(cfg).compare(actual.numpy(),gt.numpy(),bench.numpy())
 tol=policy['gk' if name=='gk' else ('fp16' if storage_dtype(d)==torch.float16 else 'bf16')+'_computation_outputs_including_fp32_final_state'];mixed=torch.allclose(actual.double(),gt,**tol);ok &= bool(res['success'])
 report['checks'][name]=dict(mixed_pass=mixed,**tol,max_abs_error=float((actual-gt).abs().max()),ct_l1_success=bool(res['success']),ct_result=res)
 for label,t in [('dut',actual),('cpu_fp64',gt),('fla',bench)]:torch.save(t,d/f'{name}_{label}_compared.pt')
if x['initial_state'] is None:
 assert a.dut_format=='pt','Binary probe currently requires an explicit initial_state; use Stable for None'
 unchanged=torch.load(d/'initial_state_after.pt',weights_only=True) is None
elif a.dut_format=='bin':unchanged=(d/'initial_state.bin').read_bytes()==(d/'initial_state_after.bin').read_bytes()
else:unchanged=torch.equal(torch.load(d/'initial_state_after.pt',weights_only=True),x['initial_state'])
report['initial_state_present']=x['initial_state'] is not None
report['initial_state_unchanged']=unchanged;ok &= unchanged
# The runner also supplies four norm-save outputs. Identity branch must preserve
# exactly the original q/k values; this checks actual caller-provided storage.
if not x.get('use_qk_l2norm_in_kernel',False):
 aux={}
 for name in ['q','k']:
  original=x[name]
  if layout=='BSND':original=original.transpose(1,2)
  if layout=='TND':original=original.transpose(0,1)
  if a.dut_format=='bin':
   raw=torch.from_numpy(np.fromfile(d/f'{name}_hat_dut.bin',np.uint16));saved=raw.view(storage_dtype(d)).reshape(original.shape)
   rstd=torch.from_numpy(np.fromfile(d/f'{name}_rstd_dut.bin',np.float32))
  else:
   saved=torch.load(d/f'{name}_hat_dut.pt',weights_only=True)
   rstd=torch.load(d/f'{name}_rstd_dut.pt',weights_only=True)
  aux[name+'_hat_identity']=torch.equal(saved,original)
  aux[name+'_rstd_identity']=bool(torch.all(rstd==1))
 assert all(aux.values()),aux
 report['norm_save_identity_checks']=aux

report['success']=bool(ok);(d/'forward_fla_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n')
print({n:{k:v[k] for k in ['mixed_pass','ct_l1_success','max_abs_error']} for n,v in report['checks'].items()});print('initial_state_unchanged',unchanged)
raise SystemExit(0 if ok else 1)
