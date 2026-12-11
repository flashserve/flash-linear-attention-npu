"""Materialize saved fixed-FLA inputs as canonical private Prepare inputs; values unchanged."""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import torch
from stage0 import expected
p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
if a.output.exists() and any(a.output.iterdir()):raise ValueError('Output directory must be empty')
r=json.loads((a.reference/'reference_report.json').read_text());assert r['fla_commit']=='b0de6fc886300ef99b019591cd67abca3f77527b'
x=torch.load(a.reference/'inputs.pt',weights_only=True);q=x['q'];B,S,H,K=q.shape;assert K in (64,128) and q.dtype in (torch.bfloat16,torch.float16)
N=x['v'].shape[2];cu=x['cu_seqlens'] or []
data={n:x[n].transpose(1,2).contiguous() for n in ('q','k','v')}
for n in ('g','b_gate','w_gate'):
 t=x[n].unsqueeze(0) if cu else x[n];data[n]=t.transpose(1,2).float().contiguous()
data.update(A_log=x.get('A_log',torch.zeros(N)),dt_bias=x.get('dt_bias',torch.zeros(N*K)))
norm=bool(x.get('use_qk_l2norm_in_kernel',False));gate=bool(x.get('use_gate_in_kernel',False));safe=bool(x.get('safe_gate',False));exp=bool(x.get('use_exp2',True))
bounds=[(0,a,b) for a,b in zip(cu,cu[1:])] if cu else [(b,0,S) for b in range(B)]
d=a.output;d.mkdir(parents=True,exist_ok=True);(d/'head_dim.txt').write_text(str(K)+'\n')
for n,t in data.items():(d/(n+'.bin')).write_bytes(t.view(torch.uint16).numpy().tobytes() if t.dtype in (torch.bfloat16,torch.float16) else t.numpy().tobytes())
(d/'meta.txt').write_text(' '.join(map(str,[B,H,N,S,int(norm),int(gate),int(safe),int(exp),0,len(cu)]+cu))+'\n');torch.save(data,d/'inputs.pt');(d/'storage_dtype.txt').write_text(str(q.dtype).split('.')[-1]+'\n')
for dtype,label in ((torch.float64,'gt'),(torch.float32,'bench')):
 for n,t in expected(data,bounds,norm,gate,safe,exp,dtype).items():torch.save(t,d/f'{n}_{label}.pt')
# Genuine fixed-FLA device output replaces CPU bench for gk, with matching head-major layout/domain.
torch.save(torch.load(a.reference/'gk_fla.pt',weights_only=True),d/'gk_bench.pt')
manifest={'implementation_role':'ascendc_prepare_stage0','source_fla_commit':r['fla_commit'],'source_input_sha256':hashlib.sha256((a.reference/'inputs.pt').read_bytes()).hexdigest(),'canonical_input_sha256':hashlib.sha256((d/'inputs.pt').read_bytes()).hexdigest(),'gk_bench_source':'saved original FLA Triton Ascend device gk','qk_aux_bench_source':'identity Stage0 input, CPU FP32'}
(d/'input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
