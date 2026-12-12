"""One independent process measures each batch once after its own ten warmups."""
import argparse
import gc
import json
import torch
import torch_npu
from cases import make_case,MUTABLE
from baseline import model_baseline

parser=argparse.ArgumentParser()
parser.add_argument('--implementation',choices=('native','triton'),required=True)
parser.add_argument('--batches',type=int,nargs='+',required=True)
parser.add_argument('--dtype',choices=('float32','bfloat16'),required=True)
args=parser.parse_args()
torch.npu.set_device(0)
if args.implementation=='native':
    from fla_npu.ops.ascendc import npu_glm_kda_pd_verify as function
else:
    function=model_baseline

def measure(batch):
    case=make_case((6,)*batch,state_dtype=getattr(torch,args.dtype))
    original,device=case.clone('npu:0'),case.clone('npu:0')
    def restore():
        for name in MUTABLE: device.backing[name].copy_(original.backing[name])
    for _ in range(10):
        restore()
        function(*device.arguments(),**device.attributes)
    restore()
    torch.npu.synchronize()
    torch_npu.npu.mstx.mark(f'FORMAL_B{batch}_BEGIN',torch.npu.current_stream())
    output=function(*device.arguments(),**device.attributes)
    torch_npu.npu.mstx.mark(f'FORMAL_B{batch}_END',torch.npu.current_stream())
    torch.npu.synchronize()
    assert tuple(output.shape)==(batch*6,96,128)
    print(json.dumps(dict(implementation=args.implementation,batch=batch,dtype=args.dtype,
                         formal_calls=1,warmup_calls=10,output_shape=list(output.shape))),flush=True)

for batch in args.batches:
    measure(batch)
    gc.collect()
    torch.npu.empty_cache()
