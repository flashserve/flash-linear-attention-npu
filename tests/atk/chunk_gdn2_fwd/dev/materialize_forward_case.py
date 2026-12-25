"""Reorder saved fixed-FLA input values into a requested public qkv layout."""
import argparse,hashlib,json,os
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import torch
p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('output',type=Path);p.add_argument('--layout',choices=['BSND','BNSD','TND','NTD'],default='BSND');a=p.parse_args()
if a.output.exists() and any(a.output.iterdir()):raise ValueError('Use an empty output directory')
x=torch.load(a.reference/'inputs.pt',weights_only=True);B,S,H,K=x['q'].shape;N=x['v'].shape[2];assert K in (64,128) and x['q'].dtype in (torch.bfloat16,torch.float16)
x['layout']=a.layout
for name in ['q','k','v']:
 t=x[name]
 if a.layout=='BNSD':t=t.transpose(1,2)
 if a.layout in ['TND','NTD']:
  assert B==1;t=t.squeeze(0)
  if a.layout=='NTD':t=t.transpose(0,1)
 x[name]=t.contiguous()
cu=x['cu_seqlens'] or []
out=a.output;out.mkdir(parents=True,exist_ok=True);(out/'head_dim.txt').write_text(str(K)+'\n');torch.save(x,out/'inputs.pt');(out/'storage_dtype.txt').write_text(str(x['q'].dtype).split('.')[-1]+'\n')
values={k:x[k] for k in ['q','k','v','g','b_gate','w_gate','initial_state']};values.update(A_log=x.get('A_log',torch.zeros(N)),dt_bias=x.get('dt_bias',torch.zeros(N*K)))
for name,t in values.items():
 if t is not None:(out/f'{name}.bin').write_bytes(t.contiguous().view(torch.uint16).numpy().tobytes() if t.dtype in (torch.bfloat16,torch.float16) else t.contiguous().numpy().tobytes())
code=['BSND','BNSD','TND','NTD'].index(a.layout)
meta=[code,B,H,N,S,int(x.get('use_qk_l2norm_in_kernel',False)),int(x.get('use_gate_in_kernel',False)),int(x.get('safe_gate',False)),int(x.get('use_exp2',True)),int(x['state_v_first']),len(cu)]+[int(x[n].dtype==torch.bfloat16) for n in ['g','b_gate','w_gate']]+cu
(out/'full_meta.txt').write_text(' '.join(map(str,meta))+'\n')
(out/'input_manifest.json').write_text(json.dumps({'implementation_role':'ascendc_dut','source_reference':str(a.reference),'source_sha256':hashlib.sha256((a.reference/'inputs.pt').read_bytes()).hexdigest(),'input_sha256':hashlib.sha256((out/'inputs.pt').read_bytes()).hexdigest(),'layout':a.layout,'value_change':'none; qkv axes reordered only'},indent=2)+'\n')
