import importlib.metadata
"""Check actual GDN2 S1 score payload: b belongs only to Kplus, before dot."""
import argparse
import json
import math
import os
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_name, storage_tolerance, storage_dim
from ct.dual_compare import DualBenchmarkValidator,resolve_dual_config
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_l1 import json_value
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory;D=storage_dim(d)
B,H,N,S,norm,gate,safe,exp,stop,ncu,*cu=map(int,(d/'meta.txt').read_text().split())
assert stop>=1
tr=json.loads((d/'trace_report.json').read_text());assert tr['success']
data=torch.load(d/'inputs.pt',weights_only=True);raw=(d/'workspace_dut.bin').read_bytes()
# Local Stage1 check consumes the exact Stage0 boundary, checked independently
# by stage0.py. Recomputing norm then rounding BF16 would test upstream ties.
def captured(name,shape,bf=False):
    t=torch.from_numpy(np.fromfile(d/f'{name}_dut.bin',dtype=np.uint16 if bf else np.float32))
    return (t.view(storage_dtype(d)).float() if bf else t).reshape(shape)
qhat=captured('q_hat',(B,H,S,D),True);khat=captured('k_hat',(B,H,S,D),True)
gk=captured('gk',(B,N,S,D))
qhat,khat,gk=(torch.nn.functional.pad(t,(0,128-D)) for t in (qhat,khat,gk))
chunks=[(0,o,min(o+64,b)) for a,b in zip(cu,cu[1:]) for o in range(a,b,64)] if cu else [(b,o,min(o+64,S)) for b in range(B) for o in range(0,S,64)]
actual={n:[] for n in ('qplus','kplus','kminus')};truth={n:[] for n in actual};bench={n:[] for n in actual}
for r in sorted(tr['records'],key=lambda r:(r['task'],r['aiv'])):
    idx=r['task']*2+r['aiv'];off=tr['trace_base_bytes']+tr['total_work']*512+idx*0x24000
    payload=torch.from_numpy(np.frombuffer(raw[off:off+0x24000],dtype=np.float32).copy())
    b,begin,end=chunks[r['chunk']];m=end-begin;head=(r['task']%((N+1)//2))*2+r['aiv'];qh=head//(N//H)
    actual['qplus'].append(payload[:8192].reshape(64,128)[:m]);actual['kplus'].append(payload[8192:16384].reshape(64,128)[:m])
    for dtype,label,save in ((torch.float64,'gt',truth),(torch.float32,'bench',bench)):
        q=qhat[b,qh,begin:end].to(dtype)
        k=khat[b,qh,begin:end].to(dtype)
        g=gk[b,head,begin:end].to(dtype)
        erase=torch.nn.functional.pad(data['b_gate'][b,head,begin:end],(0,128-D)).to(dtype)
        qp=torch.empty_like(q);kp=torch.empty_like(k);km=[]
        for band in range((m+15)//16):
            first=band*16;last=min(first+16,m);mid=(first+last)//2
            diff=g[first:last]-g[mid]
            if exp:diff=diff.clamp(-126.,120.)*math.log(2)
            else:diff=diff.clamp(-126*math.log(2),120*math.log(2))
            factor=diff.exp();qp[first:last]=q[first:last]*factor;kp[first:last]=(k[first:last]*erase[first:last])*factor
            diff=g[mid]-g[:last]
            if exp:diff=diff.clamp(-126.,120.)*math.log(2)
            else:diff=diff.clamp(-126*math.log(2),120*math.log(2))
            km.append(k[:last]*diff.exp())
        for name,value in (('qplus',qp),('kplus',kp),('kminus',torch.cat(km))):
            save[name].append(value)
    cursor=16384;pieces=[]
    for band in range(4):
        size=(band+1)*16*128
        if band*16<m:pieces.append(payload[cursor:cursor+size].reshape((band+1)*16,128)[:min((band+1)*16,m)])
        cursor+=size
    actual['kminus'].append(torch.cat(pieces))
report={'ct_version':importlib.metadata.version('ct-tool'),'implementation_role':'ascendc_prepare_stage1','full_forward_acceptance':False,'ct_role':'CT L1 local operand check; CPU FP32 bench; full fixed-FLA acceptance remains separate','bench_source':'CPU FP64/FP32 operand arithmetic from captured S0 qhat/khat/gk; S0 separately checked; full FLA acceptance remains separate','checks':{}}
ok=True
for name in actual:
    dut,gt,ref=(torch.cat(v[name]).reshape(-1) for v in (actual,truth,bench))
    cfg,_=resolve_dual_config(level='L1',dtype='float32');result=DualBenchmarkValidator(cfg).compare(dut.numpy(),gt.numpy(),ref.numpy())
    mixed=torch.allclose(dut.double(),gt,rtol=1e-5,atol=1e-6)
    report['checks'][name]=dict(mixed_pass=mixed,rtol=1e-5,atol=1e-6,max_abs_error=float((dut-gt).abs().max()),ct_l1_success=bool(result['success']),ct_result=result)
    ok &= bool(result['success'])
    for label,value in (('dut',dut),('gt',gt),('bench',ref)):torch.save(value,d/f'{name}_{label}.pt')
report['acceptance']='CT0.6.1 L1; mixed tolerance diagnostic only';report['success']=bool(ok);(d/'stage1_report.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False)+'\n')
print({k:{i:v[i] for i in ('mixed_pass','ct_l1_success','max_abs_error')} for k,v in report['checks'].items()})
raise SystemExit(0 if ok else 1)
