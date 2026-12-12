"""Exercise the exact patched methods with synthetic projections, without loading a model."""
import ast
import __future__
import hashlib
import json
from pathlib import Path
import sys
from types import MethodType,SimpleNamespace
import torch
import torch_npu
from cases import make_case,NAMES
from compare import check

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference'))
from reference import reference


def load_methods(metadata,events):
    source=ROOT/'sources/model-adapted/vllm_ascend/models/glm5next/kda.py'
    tree=ast.parse(source.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Glm5NextLinearAttention')
    nodes=[x for x in cls.body if getattr(x,'name',None) in ('_forward','_can_pd_verify','_pd_verify')]
    env=dict(torch=torch,get_forward_context=lambda:SimpleNamespace(attn_metadata={'test':metadata}),
             wait_for_kv_layer_from_connector=lambda _:events.append('wait'),
             record_attention_compute_start=lambda:events.append('attention'),
             maybe_save_kv_layer_to_connector=lambda *_:events.append('save'))
    exec(compile(ast.Module(nodes,type_ignores=[]),str(source),'exec',flags=__future__.annotations.compiler_flag),env)
    return env


def run(dtype,capacity,batch=2):
    from fla_npu.ops.ascendc import npu_glm_kda_pd_verify
    lengths=(1,5) if batch==2 else (6,)*batch
    tokens=sum(lengths)
    pages=(4,2) if batch==2 else tuple(range(1,batch+1))
    original=make_case(lengths,capacity=capacity,state_dtype=dtype,padded=True,pages=pages)
    expected,actual=original.clone(),original.clone('npu:0')
    want=reference(*expected.arguments(),**expected.attributes)
    d=actual.tensors
    metadata=SimpleNamespace(num_spec_decodes=batch,num_decodes=0,num_prefills=0,num_actual_tokens=tokens,
        spec_query_start_loc=d['query_start_loc'],spec_state_indices_tensor=d['state_indices'][:,None],
        spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=SimpleNamespace(num_accepted_tokens=d['conv_num_accepted'])))
    records=SimpleNamespace(correction=d['correction'],key_gate=d['key_gate'],decay_cache=d['decay_cache'],normalized_key_cache=d['normalized_key_cache'])
    events=[]
    methods=load_methods(metadata,events)
    def project(layer,hidden):
        events.append('projection')
        return d['qkv'],d['g1'],d['beta'],d['g2']
    def invoke(*args,**kwargs):
        events.append('verify')
        assert len(args)==17
        for index,name in enumerate(NAMES):
            # Weight and contiguous metadata preparation may allocate, state/record storage must alias.
            if name in ('conv_history','checkpoint','correction','key_gate','decay_cache','normalized_key_cache'):
                assert args[index].data_ptr()==d[name].data_ptr(),name
        out=npu_glm_kda_pd_verify(*args,**kwargs)
        captured.append(out)
        return out
    def output_projection(x):
        events.append('o_projection')
        assert x.shape==(capacity,12288)
        return (x,)
    captured=[]
    layer=SimpleNamespace(prefix='test',_verify_conv_weight=d['conv_taps'],_verify_norm_weight=d['norm_weight'].float(),
        _conv_state_dim_first=False,kv_cache=(d['conv_history'],d['checkpoint']),recoverssm_records=records,
        A_log=d['a_log'],dt_bias=d['dt_bias'],kda_lower_bound=-5.,o_norm=SimpleNamespace(eps=1e-6),
        _fla_verify_op=invoke,projection_tp=SimpleNamespace(project=project),local_num_heads=96,head_dim=128,
        o_proj=output_projection,is_pcp_decode_sharded=False)
    for name in ('_forward','_can_pd_verify','_pd_verify'):
        setattr(layer,name,MethodType(methods[name],layer))
    output=layer._forward(torch.empty((tokens,12288),dtype=torch.bfloat16,device='npu:0'),None)
    torch.npu.synchronize()
    assert events==['projection','wait','attention','verify','save','o_projection'],events
    assert torch.equal(output.cpu(),captured[0].cpu()[:tokens].flatten(1))
    measurements=check(original,actual,captured[0],expected,want)
    saved_starts=metadata.spec_query_start_loc
    saved_pages=metadata.spec_state_indices_tensor
    saved_accepted=metadata.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens
    for invalid_batch in (0,17):
        metadata.spec_query_start_loc=torch.zeros(invalid_batch+1,dtype=torch.int32,device='npu:0')
        metadata.spec_state_indices_tensor=torch.zeros((invalid_batch,1),dtype=torch.int32,device='npu:0')
        metadata.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens=torch.zeros(invalid_batch,dtype=torch.int32,device='npu:0')
        assert not layer._can_pd_verify(d['qkv'],d['g1'],d['beta'],d['g2'],metadata)
    metadata.spec_query_start_loc=saved_starts
    metadata.spec_state_indices_tensor=saved_pages
    metadata.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens=saved_accepted
    assert not layer._can_pd_verify(d['qkv'][:,:24576],d['g1'],d['beta'],d['g2'],metadata)
    metadata.num_decodes=1
    assert not layer._can_pd_verify(d['qkv'],d['g1'],d['beta'],d['g2'],metadata)
    metadata.num_decodes=0
    layer._conv_state_dim_first=True
    assert not layer._can_pd_verify(d['qkv'],d['g1'],d['beta'],d['g2'],metadata)
    return dict(dtype=str(dtype),batch=batch,capacity=capacity,events=events,measurements=measurements,passed=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    records=[]
    for dtype in (torch.float32,torch.bfloat16):
        for batch,capacity in ((2,6),(2,192),(1,6),(12,72),(16,96)):
            record=run(dtype,capacity,batch)
            records.append(record)
            print(json.dumps(record),flush=True)
    source=ROOT/'sources/model-adapted/vllm_ascend/models/glm5next/kda.py'
    (ROOT/'test/evidence/model-call.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope='exact patched methods, synthetic TP projections and identity O projection; no model startup or HCCL execution',cases=records),indent=2)+'\n')
