"""Additional operator-wide boundaries; the candidate comparison set is frozen."""
import json
from pathlib import Path
import torch
import torch_npu
from cases import make_case, NAMES, MUTABLE
from check_native import run
from compare import exact

ROOT=Path(__file__).resolve().parents[1]


def offset_every_tensor(case):
    for name in NAMES:
        if name in ('conv_history','checkpoint','state_indices'):
            continue
        tensor=case.tensors[name]
        raw=torch.full((tensor.numel()+32,),11,dtype=tensor.dtype)
        view=torch.as_strided(raw,tensor.shape,tensor.stride(),16)
        view.copy_(tensor)
        case.tensors[name],case.backing[name]=view,raw
    return case


if __name__=='__main__':
    torch.npu.set_device(0)
    from fla_npu.ops.ascendc import npu_glm_kda_pd_verify
    records=[]
    for dtype in (torch.float32,torch.bfloat16):
        for name,config in [
            ('L3_L4',dict(lengths=(3,4),padded=True,capacity=11,accepted=(2,5))),
            ('Bpositive_C0',dict(lengths=(0,0),capacity=0)),
            ('multiwave_B33',dict(lengths=tuple((i%7) for i in range(33)),padded=True)),
            ('R_eq_B',dict(lengths=(3,4,1),padded=True)),
            ('P1_RgreaterP_null',dict(lengths=(3,4,6,1,0),pages=(0,0,0,0,0),capacity=19)),
            ('all_storage_offsets',dict(lengths=(4,3),padded=True,gamma_dtype=torch.bfloat16)),
            ('epsilon_and_small_gate',dict(lengths=(4,3,6),lower_bound=-1e-5)),
        ]:
            case=make_case(state_dtype=dtype,**config)
            if name=='R_eq_B':
                for key in MUTABLE[1:]:
                    case.tensors[key]=case.tensors[key][:len(config['lengths'])]
            if name=='P1_RgreaterP_null':
                for key in ('conv_history','checkpoint'):
                    case.tensors[key]=case.tensors[key][:1]
            if name=='all_storage_offsets':
                offset_every_tensor(case)
            if name=='epsilon_and_small_gate':
                case.attributes['norm_eps']=0.125
            measurement=run(case,npu_glm_kda_pd_verify)
            item=dict(dtype=str(dtype),case=name,measurements=measurement,passed=True)
            records.append(item)
            print(name,str(dtype),'PASS',flush=True)
        case=offset_every_tensor(make_case(lengths=(6,4,3,1),state_dtype=dtype,padded=True))
        first=None
        for replay in range(3):
            actual=case.clone('npu:0')
            output=npu_glm_kda_pd_verify(*actual.arguments(),**actual.attributes)
            torch.npu.synchronize()
            snapshot=[output.cpu()]+[actual.backing[n].cpu() for n in MUTABLE]
            if first is not None:
                assert all(exact(a,b) for a,b in zip(first,snapshot))
            first=snapshot
        records.append(dict(dtype=str(dtype),case='same_input_bitwise_repeat',repeats=3,passed=True))
    (ROOT/'test/evidence/final-edges.json').write_text(json.dumps(records,indent=2)+'\n')
