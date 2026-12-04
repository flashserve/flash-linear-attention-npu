import copy
import json
from pathlib import Path

root=Path(__file__).resolve().parent
template=json.loads((root/'atk_chunk_kda_bwd_finalize_gva.json').read_text())[0]
definitions=[
    dict(HK=16,ratio=2,T=129,norm=False,lengths=None,output_layout='BNSD',rank=4),
    dict(HK=16,ratio=3,T=129,norm=True,lengths=[0,1,64,64,0],output_layout='TND',rank=3),
    dict(HK=16,ratio=8,T=16,norm=True,lengths=None,output_layout='BSND',rank=4),
    dict(HK=3,ratio=1,T=65,norm=False,lengths=None,output_layout='NTD',rank=3),
    dict(HK=3,ratio=1,T=65,norm=True,lengths=[0,1,64],output_layout='TND',rank=3),
    dict(HK=1,ratio=3,T=33,norm=False,beta_mode=1,lengths=None,output_layout='NTD',rank=3),
    dict(HK=3,ratio=7,T=65,norm=True,beta_mode=2,lengths=[0,32,33,0],output_layout='TND',rank=3),
    dict(HK=1,ratio=16,T=129,norm=True,lengths=None,output_layout='BNSD',rank=4),
]
rows=[]
for i,attributes in enumerate(definitions):
    row=copy.deepcopy(template)
    spec=json.loads(next(x['range_values'] for x in row['inputs'] if x['name']=='case_spec'))
    spec.update(B=1,beta_dtype='fp32',raw_g_dtype='fp32' if i%2 else 'bf16',gate_mode='ordinary',seed=20261303+i)
    spec.update(attributes)
    spec.update(case_id=i,H=spec['HK']*spec['ratio'],HV=spec['HK']*spec['ratio'])
    row.update(id=i,name=f'finalize_gva_extra_{i}',default_seed=spec['seed'])
    for x in row['inputs']:
        if x['name']=='case_id': x['range_values']=i
        if x['name']=='case_spec': x['range_values']=json.dumps(spec)
    rows.append(row)
(root/'atk_finalize_gva_extra.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Generated',len(rows),'additional branch/regression cases')
