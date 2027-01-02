"""Validate actual per-work/per-AIV Stage0 records and same-slot reuse."""
import argparse
import json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--require-reuse',action='store_true');a=p.parse_args();d=a.directory
B,H,N,S,norm,gate,safe,exp,stop,ncu,*cu=map(int,(d/'meta.txt').read_text().split())
chunks=sum((b-a+63)//64 for a,b in zip(cu,cu[1:])) if cu else B*((S+63)//64)
part=(N+1)//2;work=chunks*part
raw=np.fromfile(d/'workspace_dut.bin',dtype=np.uint32)
records=[];base=None;cores=None
for pos in np.flatnonzero(raw==0x47444e32):
    if pos%8 or pos+64>raw.size or not np.all(raw[pos:pos+8]==0x47444e32):continue
    r=raw[pos:pos+64].reshape(8,8)
    assert np.all(r==r[:,0,None]),'Trace field replication corrupt'
    magic,block,core,aiv,task,chunk,count,flags=map(int,r[:,0])
    assert 0<=task<work and aiv in (0,1) and task%block==core and chunk==task//part and flags==(15 if stop>=1 else 7)
    assert 2*(task%part)+aiv<N,'Inactive AIV unexpectedly wrote trace'
    expected_base=int(pos*4-(task*2+aiv)*256)
    if base is None:base=expected_base;cores=block
    assert expected_base==base and block==cores,'Trace crosses slot/region boundaries'
    records.append(dict(core=core,aiv=aiv,task=task,chunk=chunk,slot=aiv,use_count=count,stage_code=flags))
expected={(w,v) for w in range(work) for v in (0,1) if (w%part)*2+v<N}
assert {(r['task'],r['aiv']) for r in records}==expected and len(records)==len(expected),'Missing or duplicate tasks'
assert base>=cores*2*0x45400 and base+work*512<=raw.nbytes,'Trace overlaps data or overflows workspace'
maximum=0
for core in range(cores):
    for aiv in (0,1):
        rr=sorted((r for r in records if r['core']==core and r['aiv']==aiv),key=lambda r:r['task'])
        assert [r['use_count'] for r in rr]==list(range(1,len(rr)+1))
        maximum=max(maximum,len(rr))
if a.require_reuse:assert maximum>=2,'No same-core slot reuse observed'
report=dict(success=True,block_dim=cores,total_work=work,trace_records=len(records),trace_base_bytes=base,max_same_core_slot_uses=maximum,records=records)
(d/'trace_report.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='records'})
