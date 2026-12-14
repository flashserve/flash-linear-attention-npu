"""Check every requested H96 batch against the unchanged numerical policy."""
import argparse
import json
from pathlib import Path
import torch
import torch_npu
from cases import make_case
from check_native import run
from baseline import model_baseline

parser=argparse.ArgumentParser()
parser.add_argument('--batches',type=int,nargs='+',required=True)
parser.add_argument('--output',required=True)
args=parser.parse_args()
torch.npu.set_device(0)
from fla_npu.ops.ascendc import npu_glm_kda_pd_verify
records=[]
for batch in args.batches:
    for dtype in (torch.float32,torch.bfloat16):
        case=make_case((6,)*batch,state_dtype=dtype)
        assert case.tensors['checkpoint'].shape[1]==96
        for label,operator in [('native',npu_glm_kda_pd_verify),('triton',model_baseline)]:
            measurements=run(case,operator)
            records.append(dict(batch=batch,dtype=str(dtype),implementation=label,passed=True,measurements=measurements))
        print(json.dumps(dict(batch=batch,dtype=str(dtype),native=True,triton=True)),flush=True)
Path(args.output).write_text(json.dumps(records,indent=2)+'\n')
