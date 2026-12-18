"""Compare grouped reference against independent single-head decomposition."""
import json
import os
from pathlib import Path
import torch
import reference as grouped

torch.set_num_threads(1)
source = Path('/home/yqw/worktool/work_tool/FLA_ATK/chunk_kda_bwd_finalize/executor_chunk_kda_bwd_finalize.py').read_text()
source = source[source.index('"""Independent full Finalize equations'):source.index('\ndef run_npu(')]
# Preserve FP64 contributions at the oracle boundary, before interface rounding.
source = source.replace("dtype=torch.bfloat16) for n in ('dq', 'dk', 'dv')", "dtype=dtype) for n in ('dq', 'dk', 'dv')")
oracle = {}
exec(source, oracle)
cases=json.loads(Path(__file__).with_name('atk_chunk_kda_bwd_finalize_gva.json').read_text())
for index, case in enumerate(cases):
    if index % int(os.getenv('GVA_SHARDS','1')) != int(os.getenv('GVA_SHARD','0')):
        continue
    spec=json.loads(next(x['range_values'] for x in case['inputs'] if x['name']=='case_spec'))
    data, cu, chunks=grouped.build_inputs(spec,spec['seed'])
    actual=grouped.reference(data,spec,chunks,True)
    assert len(actual)==7 and all(torch.isfinite(x).all() for x in actual)
    # Expand only CPU reference inputs to independently apply the frozen equations.
    expanded=dict(data)
    axis=0 if spec['lengths'] is not None else 1
    for n in ('q','k','q_rstd','k_rstd'):
        if n in data: expanded[n]=data[n].repeat_interleave(spec['ratio'],dim=axis)
    single_spec=dict(spec,norm=False,output_layout='NTD' if axis==0 else 'BNSD',rank=3 if axis==0 else 4)
    outputs=oracle['reference'](expanded,single_spec,chunks,True)
    for j,n in enumerate(('q','k')):
        value=outputs[j].unflatten(axis,(spec['HK'],spec['ratio'])).sum(axis+1)
        saved=data[n].double()
        if spec['norm']:
            value=(value-saved*(value*saved).sum(-1,keepdim=True))*data[n+'_rstd'].double()[...,None]
        expected=grouped.round_bfloat16(value)
        if spec['output_layout'] in ('BSND','TND'): expected=expected.transpose(-3,-2).contiguous()
        if axis==1 and spec['rank']==3: expected=expected.squeeze(0)
        torch.testing.assert_close(actual[j],expected,rtol=0,atol=0)
    print(f'CPU_REFERENCE {index+1}/200 PASS',flush=True)
print('CPU_REFERENCE_SHARD_COMPLETE; NPU_NOT_TESTED',flush=True)
