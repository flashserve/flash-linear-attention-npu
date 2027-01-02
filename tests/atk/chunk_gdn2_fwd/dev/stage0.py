import importlib.metadata
"""Generate same-input CPU FP64/FP32 Stage0 goldens or check actual C++ DUT dumps."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_name, storage_tolerance
import torch.nn.functional as F


def expected(data, bounds, norm, gate, safe, exp, dtype):
    q,k,g=(data[n].to(dtype) for n in ('q','k','g'))
    result={}
    for name,x in (('q',q),('k',k)):
        rstd=(x.square().sum(-1)+1e-6).rsqrt() if norm else torch.ones_like(x[...,0])
        result[name+'_rstd']=rstd
        result[name+'_hat']=x*rstd[...,None] if norm else x
    if gate:
        eig=data['A_log'].to(dtype).exp().reshape(1,-1,1,1)
        x=g+data['dt_bias'].to(dtype).reshape(1,-1,1,q.shape[-1])
        g=-5*torch.sigmoid(eig*x) if safe else -eig*F.softplus(x)
    if exp:g=g/math.log(2)
    result['gk']=torch.empty_like(g)
    for batch,begin,end in bounds:
        for offset in range(begin,end,64):
            result['gk'][batch,:,offset:min(offset+64,end)]=g[batch,:,offset:min(offset+64,end)].cumsum(1)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['generate','compare'])
    p.add_argument('directory',type=Path)
    p.add_argument('--batch',type=int,default=1);p.add_argument('--heads',type=int,default=2)
    p.add_argument('--qk-heads',type=int);p.add_argument('--lengths',type=int,nargs='+',default=[16])
    p.add_argument('--dim',type=int,choices=[64,128],default=128)
    p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16')
    p.add_argument('--norm',action='store_true');p.add_argument('--gate',action='store_true')
    p.add_argument('--safe',action='store_true');p.add_argument('--exp2',action='store_true')
    args=p.parse_args();d=args.directory
    if args.action=='generate':
        if d.exists() and any(d.iterdir()):raise ValueError('Use an empty output directory')
        d.mkdir(parents=True,exist_ok=True);torch.manual_seed(1729)
        D=args.dim;B=args.batch;N=args.heads;H=args.qk_heads or N;S=sum(args.lengths)
        if len(args.lengths)>1 and B!=1:raise ValueError('varlen requires B=1')
        data={name:(torch.randn(B,H if name!='v' else N,S,D)*0.05).to(getattr(torch,args.dtype)) for name in ('q','k','v')}
        data.update(g=torch.randn(B,N,S,D)*0.3-2 if args.gate else -torch.rand(B,N,S,D)*0.01,
                    b_gate=torch.rand(B,N,S,D),w_gate=torch.rand(B,N,S,D),
                    A_log=torch.randn(N)*0.1-1,dt_bias=torch.randn(N*D)*0.05)
        cu=[0]+torch.tensor(args.lengths).cumsum(0).tolist() if len(args.lengths)>1 else []
        bounds=[(0,a,b) for a,b in zip(cu,cu[1:])] if cu else [(b,0,S) for b in range(B)]
        for name,x in data.items():
            (d/(name+'.bin')).write_bytes(x.contiguous().view(torch.uint16).numpy().tobytes() if x.dtype in (torch.bfloat16,torch.float16) else x.contiguous().numpy().tobytes())
        values=[B,H,N,S,int(args.norm),int(args.gate),int(args.safe),int(args.exp2),0,len(cu)]+cu
        (d/'meta.txt').write_text(' '.join(map(str,values))+'\n')
        torch.save(data,d/'inputs.pt')
        (d/'storage_dtype.txt').write_text(args.dtype+'\n');(d/'head_dim.txt').write_text(str(D)+'\n')
        for dtype,label in ((torch.float64,'gt'),(torch.float32,'bench')):
            for name,x in expected(data,bounds,args.norm,args.gate,args.safe,args.exp2,dtype).items():
                if label=='bench' and name in ('q_hat','k_hat'):x=x.to(storage_dtype(d)).float()
                torch.save(x,d/(name+'_'+label+'.pt'))
        (d/'input_manifest.json').write_text(json.dumps({'implementation_role':'ascendc_prepare_stage0','input_sha256':hashlib.sha256((d/'inputs.pt').read_bytes()).hexdigest(),'arguments':vars(args)|{'directory':str(d)}},default=str,indent=2)+'\n')
        return
    from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
    report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare_stage0','full_forward_acceptance':False,'checks':{}}
    ok=True
    for name in ('gk','q_hat','k_hat','q_rstd','k_rstd'):
        gt=torch.load(d/(name+'_gt.pt'),weights_only=True);bench=torch.load(d/(name+'_bench.pt'),weights_only=True)
        bf=name in ('q_hat','k_hat');raw=np.fromfile(d/(name+'_dut.bin'),dtype=np.uint16 if bf else np.float32)
        dut=torch.from_numpy(raw).view(storage_dtype(d)).float() if bf else torch.from_numpy(raw)
        dut=dut.reshape(gt.shape);torch.save(dut,d/(name+'_dut.pt'))
        logical=storage_name(d) if bf else 'float32';config,_=resolve_dual_config(level='L1',dtype=logical)
        ct=DualBenchmarkValidator(config).compare(dut.numpy(),gt.numpy(),bench.numpy())
        # Fixed development mixed tolerance; no post-observation relaxation.
        rtol,atol=storage_tolerance(d) if bf else (1e-5,1e-6)
        mixed=torch.allclose(dut.double(),gt,rtol=rtol,atol=atol)
        report['checks'][name]={'mixed_pass':mixed,'rtol':rtol,'atol':atol,'max_abs_error':float((dut.double()-gt).abs().max()),'ct_l1_success':bool(ct['success']),'ct_result':ct}
        ok &= bool(ct['success'])
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from compare_l1 import json_value
    report['acceptance']='CT0.6.1 L1; mixed tolerance diagnostic only';report['success']=bool(ok);(d/'stage0_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{n:v[n] for n in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()},indent=2))
    raise SystemExit(0 if ok else 1)
if __name__=='__main__':main()
