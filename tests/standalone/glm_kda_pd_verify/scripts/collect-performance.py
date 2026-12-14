"""Collect all four required cases, five separate complete calls per object."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--version',default='native-v1')
parser.add_argument('--triton-version',default='triton-v1')
parser.add_argument('--objects',nargs='+',default=['native','triton'])
args=parser.parse_args()
results=[]
for template,dtype in (('T01','float32'),('T02','bfloat16')):
    for batch in (1,16):
        for implementation in args.objects:
            version=args.version if implementation=='native' else args.triton_version
            measurements=[]
            for sample in range(1,6):
                target=ROOT/f'perf/{version}/{template}-B{batch}/sample_{sample}'
                paths=list(target.rglob('op_summary_*.csv')) if target.exists() else []
                if not paths:
                    log=ROOT/f'logs/profile-{version}-{template}-B{batch}-{sample}.log'
                    command=['msprof',f'--output={target}','--ai-core=on','--aic-mode=task-based','--aic-metrics=PipeUtilization',
                             '--task-time=on','--ascendcl=on','--msproftx=on',sys.executable,'test/profile_one.py',
                             '--implementation',implementation,'--batch',str(batch),'--dtype',dtype]
                    with log.open('w') as stream: subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=120)
                    assert '"formal_calls": 1' in log.read_text(),log
                    paths=list(target.rglob('op_summary_*.csv'))
                assert len(paths)==1,paths
                rows=list(csv.DictReader(paths[0].open()))
                # The final restore consists of five TensorMove kernels. Everything after
                # its last row belongs to the single formal call; no setup is timed.
                boundary=max(i for i,r in enumerate(rows) if r['Op Name']=='aclnnInplaceCopy_TensorMoveAiCore_TensorMove')
                measured=rows[boundary+1:]
                names=[r['Op Name'] for r in measured]
                expected=(['aclnnInplaceCopy_SliceAiCore_Slice','glm_kda_pd_verify'] if batch>1 else ['glm_kda_pd_verify']) if implementation=='native' else None
                if expected is not None: assert names==expected,names
                else:
                    assert names[-2:]==['_kda_recoverssm_verify_kernel','layer_norm_gated_fwd_kernel'],names
                    assert names.count('CausalConv1d')==1,names
                    assert names.count('aclnnInplaceZero_ZerosLikeAiCore_ZerosLike')==2,names
                measurements.append(dict(sample=sample,total_us=sum(float(r['Task Duration(us)']) for r in measured),
                    csv=paths[0].relative_to(ROOT).as_posix(),kernels=measured))
            record=dict(template=template,batch=batch,dtype=dtype,implementation=implementation,version=version,
                        samples=measurements,median_us=statistics.median(m['total_us'] for m in measurements))
            results.append(record)
            (ROOT/f'test/evidence/performance-{args.version}.json').write_text(json.dumps(results,indent=2)+'\n')
            print(json.dumps({k:v for k,v in record.items() if k!='samples'}),flush=True)
