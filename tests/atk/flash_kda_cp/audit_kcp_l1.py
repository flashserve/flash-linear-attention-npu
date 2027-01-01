# SPDX-License-Identifier: BSD-3-Clause
"""Independent Ascend 2.1 post-processing. Keep ATK XLSX verdicts separately."""
import argparse
import ast
import hashlib
import io
import json
import math
import os
import re
import tarfile
from collections import Counter
from pathlib import Path

import openpyxl
import torch
from kcp_l1_math import NAMES, FP32, fields, pieces


def metrics(x,r,g):
    cutoff,err=(2**-8,2**-16) if x.dtype==torch.bfloat16 else (2**-14,2**-30)
    x,r=x.double(),r.double()
    valid=torch.isfinite(g) & torch.isfinite(x) & torch.isfinite(r)
    nf=[int((~torch.isfinite(t)).sum()) for t in (x,r,g)]
    if not valid.all():
        x,r,g=x[valid],r[valid],g[valid]
    small=g.abs()<cutoff
    def norms(t):
        diff=(g-t).abs()
        rel=diff[~small]/(g[~small].abs()+1e-7)
        return [float(rel.max()) if len(rel) else 0.,float(rel.mean()) if len(rel) else 0.,
                float(diff.square().mean().sqrt()) if len(t) else 0.,int((diff[small]>err).sum())]
    a,b=norms(x),norms(r)
    ratio=[v/max(w,err if i<3 else 1) for i,(v,w) in enumerate(zip(a,b))]
    bad=[name for name,m,limit in zip(('MARE','MERE','RMSE','small'),ratio,(5.,1.5,1.5,2.)) if not m<=limit]
    if any(nf):
        bad.append('nonfinite')
    return dict(actual=a,reference=b,ratios=ratio,small=int(small.sum()),nonfinite=nf,bad=bad)


def load_report(buf):
    book=openpyxl.load_workbook(io.BytesIO(buf),read_only=True,data_only=True)
    stats=book['statistic'].values
    names=list(next(stats))
    native={}
    for r in stats:
        idx=int(r[0])
        row=dict(zip(names,r))
        acc=row['cpu_cpu_golden_精度通过']
        status=row['运行结果']
        assert status=='SUCCESS' and str(acc) in ('True','False'),(idx,status,acc)
        details=str(row['精度详情'])
        native[idx]=dict(atk=str(acc)=='True',fail_indices=[int(j) for j in re.findall(
            r"output_(\d+).pt['\"], ['\"]result['\"]: False",details)])
    summary=list(book['summary'].values)[1]
    assert int(summary[1])==int(summary[2])==len(native)
    assert int(summary[4])==sum(r['atk'] for r in native.values())
    return native


def check(c,read,native):
    idx=c['case_id']
    p=c['cp']
    dut,ref,gold=[torch.load(io.BytesIO(read(f'{idx}_{t}.pt')),weights_only=True,map_location='cpu') for t in ('dut','ref','gold')]
    assert len({r['sig'] for r in (dut,ref,gold)})==1
    assert len(dut['meta'])==p and all(len(x['outputs'])==p for x in (dut,ref,gold))
    parts=pieces(c)
    names=fields(c)
    obs={}
    drift=set()
    tails=Counter()
    for i,meta in enumerate(dut['meta']):
        assert meta['iterations']==50 and meta['rank']==i and meta['signature']==dut['sig']
        assert meta['segments']==len(parts[i])
        assert meta['chunks']==sum((b-a+63)//64 for a,b,_ in parts[i])
        drift.update(meta['differences'])
        tails.update(meta['tail_errors'])
        for r in [dut,ref,gold]:
            assert set(r['outputs'][i])==set(names)
    for name in names:
        values=[[v[name] for v in o['outputs']] for o in (dut,ref,gold)]
        for x,r,g in zip(*values):
            assert x.shape==r.shape==g.shape,(idx,name,x.shape,r.shape,g.shape)
            assert x.dtype==r.dtype==(torch.float32 if name in FP32 else torch.bfloat16)
            assert g.dtype==torch.float64
        x,r,g=[torch.cat([t.flatten() for t in sequence]) for sequence in values]
        result=metrics(x,r,g)
        result.update(elements=x.numel(),dtype=str(x.dtype),shapes=[list(v.shape) for v in values[0]])
        if name in drift:
            result['bad'].append('unstable')
        if tails[name]:
            result['bad'].append('tail')
        obs[name]=result
    row=native[idx]
    return dict(**c,**row,input_sha256=dut['sig'],loops=50,tail=dict(tails),drift=sorted(drift),
                ok21=all(not m['bad'] for m in obs.values()),results=obs)


def process(label,base,target):
    dest=target/(label+'.jsonl')
    shard=json.loads(Path('shards',label[1:]+'.json').read_text())
    with tarfile.open(base/('kcp_10000_'+label+'.tar')) as ft:
        files={Path(row.name).name:row for row in ft if row.isfile() and (row.name.endswith('.xlsx') or re.search(r'/\d+_(dut|ref|gold)\.pt$',row.name))}
        read=lambda k:ft.extractfile(files[k]).read()
        xlsx,=[k for k in files if k.endswith('.xlsx') and 'reports' in k]
        src=read(xlsx)
        truth=load_report(src)
        (target/(label+'.xlsx')).write_bytes(src)
        assert set(truth)=={v['id'] for v in shard}
        count=Counter()
        with dest.with_suffix('.part').open('w') as out:
            for v in shard:
                c=json.loads(v['inputs'][2]['range_values'])
                assert c['case_id']==v['id']
                row=check(c,read,truth)
                count[(row['atk'],row['ok21'])]+=1
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=out,flush=True)
        dest.with_suffix('.part').replace(dest)
        print(label,count,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('labels',nargs='+')
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    torch.set_num_threads(1)
    opt.out.mkdir(parents=True,exist_ok=True)
    for name in opt.labels:
        process(name,opt.root,opt.out)
