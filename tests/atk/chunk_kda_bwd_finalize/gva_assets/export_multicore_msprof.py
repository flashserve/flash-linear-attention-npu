from pathlib import Path
import csv
import json
import math
import statistics
import subprocess

root=Path('/home/yqw/finalize_gva_multicore/performance')
directories=sorted(root.glob('atk/atk_output/*/profile/*/*/*/*/PROF*'))
if len(directories)!=2:raise RuntimeError(f'Expected two raw profiles, got {directories}')
results=[]
for directory in directories:
    case_id=int(directory.parents[1].name)
    command=['msprof','--export=on','--output='+str(directory)]
    with (root/f'msprof_export_{case_id}.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    files=list(directory.rglob('op_summary*.csv'))
    if not files:raise RuntimeError(f'No op_summary in {directory}')
    path=max(files,key=lambda x:x.stat().st_mtime)
    with path.open() as f:
        reader=csv.DictReader(f); headers=reader.fieldnames; rows=list(reader)
    selected=[r for r in rows if any('ChunkKdaBwdFinalize' in str(v) or 'chunk_kda_bwd_finalize' in str(v) for v in r.values())]
    duration=next(k for k in headers if k.replace(' ','')=='TaskDuration(us)')
    samples=[float(r[duration]) for r in selected]
    if len(samples)<20:raise RuntimeError(f'Insufficient samples case={case_id}: {len(samples)}')
    values=samples[-20:]; ordered=sorted(values)
    report=dict(case_id=case_id,metric=duration,export_command=command,captured_samples=len(samples),
        retained_samples=20,warmup_times=10,median_us=statistics.median(values),mean_us=statistics.mean(values),
        min_us=min(values),max_us=max(values),p95_us=ordered[math.ceil(.95*len(values))-1],
        samples_us=values,op_summary=str(path),raw_profile=str(directory),
        task_types=sorted(set(r.get('Task Type','') for r in selected)),
        block_counts=sorted(set(r.get('Block Num','') for r in selected)),
        op_names=sorted(set(r.get('Op Name','') for r in selected)),
        keys=sorted(set(r.get('Tiling Key',r.get('TilingKey','')) for r in selected)))
    results.append(report)
    print(json.dumps(report),flush=True)
(root/'performance_summary.json').write_text(json.dumps(results,indent=2))
