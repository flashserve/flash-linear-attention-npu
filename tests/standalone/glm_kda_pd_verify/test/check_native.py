"""Validate the installed public Python -> Stable -> ACLNN -> CATLASS path."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import torch
import torch_npu
from cases import make_case,NAMES
from compare import check

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference'))
from reference import reference


def run(case,operator):
    expected,actual=case.clone(),case.clone('npu:0')
    want=reference(*expected.arguments(),**expected.attributes)
    result=operator(*actual.arguments(),**actual.attributes)
    torch.npu.synchronize()
    return check(case,actual,result,expected,want)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.npu.set_device(0)
    from fla_npu.ops.ascendc import npu_glm_kda_pd_verify
    parameters=inspect.signature(npu_glm_kda_pd_verify).parameters
    assert tuple(parameters)[:17]==NAMES
    assert parameters['lower_bound'].kind==inspect.Parameter.KEYWORD_ONLY
    configs=[dict(lengths=(6,)),dict(lengths=(6,)*16),
             dict(lengths=(6,),capacity=192),dict(lengths=(6,)*16,capacity=192),
             dict(lengths=(0,1,2,5,6),capacity=20,pages=(9,2,15,4,12),accepted=(-1,0,1,6,99),padded=True),
             dict(lengths=(6,0,1),capacity=32,pages=(0,9,4),padded=True),
             dict(lengths=(0,0),capacity=12),dict(lengths=(0,),capacity=5),dict(lengths=(0,)*16,capacity=0),
             dict(lengths=(6,),zero_qk=True),dict(lengths=(1,2,5),gamma_dtype=torch.bfloat16,lower_bound=-0.01,padded=True)]
    records=[]
    for dtype in (torch.float32,torch.bfloat16):
        for index,config in enumerate(configs[:1] if args.smoke else configs):
            print('starting',str(dtype),index,flush=True)
            record=dict(dtype=str(dtype),case=index,measurements=run(make_case(state_dtype=dtype,**config),npu_glm_kda_pd_verify),passed=True)
            records.append(record)
            print(json.dumps(record),flush=True)
    (ROOT/'test/evidence/native-smoke.json' if args.smoke else ROOT/'test/evidence/native-full.json').write_text(json.dumps(records,indent=2)+'\n')
