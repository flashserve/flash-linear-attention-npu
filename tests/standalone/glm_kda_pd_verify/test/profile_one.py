"""Ten warmups then one formal complete call for an external msprof run."""
import argparse
import json
import torch
import torch_npu
from cases import make_case,MUTABLE
from baseline import model_baseline

parser=argparse.ArgumentParser()
parser.add_argument('--implementation',choices=('native','triton'),required=True)
parser.add_argument('--batch',type=int,required=True)
parser.add_argument('--dtype',choices=('float32','bfloat16'),required=True)
args=parser.parse_args()
torch.npu.set_device(0)
if args.implementation=='native':
    from fla_npu.ops.ascendc import npu_glm_kda_pd_verify as function
else: function=model_baseline
case=make_case((6,)*args.batch,state_dtype=getattr(torch,args.dtype))
original,device=case.clone('npu:0'),case.clone('npu:0')
def restore():
    for name in MUTABLE: device.backing[name].copy_(original.backing[name])
for _ in range(10):
    restore()
    function(*device.arguments(),**device.attributes)
restore()
torch.npu.synchronize()
torch_npu.npu.mstx.mark('FORMAL_BEGIN',torch.npu.current_stream())
output=function(*device.arguments(),**device.attributes)
torch_npu.npu.mstx.mark('FORMAL_END',torch.npu.current_stream())
torch.npu.synchronize()
print(json.dumps(dict(implementation=args.implementation,batch=args.batch,dtype=args.dtype,
                     formal_calls=1,warmup_calls=10,output_shape=list(output.shape))),flush=True)
