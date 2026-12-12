"""Five independent processes per implementation/dtype, with exact call-sequence checks."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--batches',type=int,nargs='+',required=True)
parser.add_argument('--version',required=True)
parser.add_argument('--single',action='store_true')
parser.add_argument('--implementations',nargs='+',choices=('native','triton'),default=['native','triton'])
args=parser.parse_args()
assert len(set(args.batches))==len(args.batches)
assert all(1<=b<=16 for b in args.batches)
assert not args.single or len(args.batches)==1
records=[]
for template,dtype in [('T01','float32'),('T02','bfloat16')]:
    for implementation in args.implementations:
        measurements={b:[] for b in args.batches}
        for sample in range(1,6):
            target=ROOT/f'perf/{args.version}/{template}-{implementation}/sample_{sample}'
            log=ROOT/f'logs/profile-{args.version}-{template}-{implementation}-{sample}.log'
            paths=list(target.rglob('op_summary_*.csv')) if target.exists() else []
            if not paths:
                command=['msprof',f'--output={target}','--ai-core=on','--aic-mode=task-based',
                         '--aic-metrics=PipeUtilization','--task-time=on','--ascendcl=on','--msproftx=on',sys.executable,
                         'test/profile_one.py' if args.single else 'test/profile_grid.py',
                         '--implementation',implementation,'--dtype',dtype,
                         '--batch' if args.single else '--batches',*[str(b) for b in args.batches]]
                with log.open('w') as stream:
                    subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=480)
                paths=list(target.rglob('op_summary_*.csv'))
            assert len(paths)==1,paths
            outputs=[]
            for line in log.read_text().splitlines():
                if line.startswith('{"implementation"'):
                    outputs.append(json.loads(line))
            assert [r['batch'] for r in outputs]==args.batches,outputs
            assert all(r['formal_calls']==1 and r['warmup_calls']==10 and r['output_shape']==[r['batch']*6,96,128] for r in outputs)
            rows=list(csv.DictReader(paths[0].open()))
            task_paths=list(paths[0].parent.glob('task_time_*.csv'))
            assert len(task_paths)==1,task_paths
            tasks=list(csv.DictReader(task_paths[0].open()))
            task_positions={(r['stream_id'],r['task_id']):i for i,r in enumerate(tasks)}
            op_rows={(r['Stream ID'],r['Task ID']):r for r in rows}
            assert len(task_positions)==len(tasks) and len(op_rows)==len(rows)
            terminal='glm_kda_pd_verify' if implementation=='native' else 'layer_norm_gated_fwd_kernel'
            ends=[i for i,r in enumerate(rows) if r['Op Name']==terminal]
            # Exactly 10 warmup calls + one formal call per batch. No autotune
            # extras or missing calls may silently change the sample selection.
            assert len(ends)==11*len(args.batches),(len(ends),args.batches,paths[0])
            for index,batch in enumerate(args.batches):
                end=ends[(index+1)*11-1]
                previous=ends[(index+1)*11-2]
                first_task=task_positions[(rows[previous]['Stream ID'],rows[previous]['Task ID'])]+1
                last_task=task_positions[(rows[end]['Stream ID'],rows[end]['Task ID'])]
                interval=tasks[first_task:last_task+1]
                # copy_ can use TensorMove or DMA. op_summary omits DMA, so
                # verify all five restorations against the complete task trace.
                assert len(interval)>=6 and all(r['stream_id']==rows[end]['Stream ID'] for r in interval)
                restores=interval[:5]
                assert all(r['kernel_name'].startswith('TensorMove_') or r['kernel_type']=='MEMCPY_ASYNC' for r in restores),restores
                measured=[op_rows[(r['stream_id'],r['task_id'])] for r in interval[5:]]
                names=[r['Op Name'] for r in measured]
                if implementation=='native':
                    assert names==(['aclnnInplaceCopy_SliceAiCore_Slice'] if batch>1 else [])+['glm_kda_pd_verify'],names
                else:
                    assert names[-2:]==['_kda_recoverssm_verify_kernel','layer_norm_gated_fwd_kernel'],names
                    assert names.count('CausalConv1d')==1 and names.count('aclnnInplaceZero_ZerosLikeAiCore_ZerosLike')==2,names
                measurements[batch].append(dict(sample=sample,total_us=sum(float(r['Task Duration(us)']) for r in measured),
                    csv=paths[0].relative_to(ROOT).as_posix(),kernels=measured,formal_call_ordinal=(index+1)*11,
                    task_csv=task_paths[0].relative_to(ROOT).as_posix(),restore_tasks=restores))
            print(json.dumps(dict(template=template,implementation=implementation,process_sample=sample,batches=args.batches)),flush=True)
        for batch in args.batches:
            record=dict(template=template,batch=batch,dtype=dtype,heads=96,implementation=implementation,
                        version=args.version,process_layout='single case' if args.single else 'sequential batch sweep; own ten warmups and input restore per case',
                        samples=measurements[batch],median_us=statistics.median(s['total_us'] for s in measurements[batch]))
            records.append(record)
            print(json.dumps({k:v for k,v in record.items() if k!='samples'}),flush=True)
        (ROOT/f'test/evidence/performance-{args.version}.json').write_text(json.dumps(records,indent=2)+'\n')
