"""Contract errors, changing graph metadata, and original Commit consumption."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
import torch_npu
from cases import make_case, restride, NAMES
from compare import check,exact,compare_values
from baseline import model_baseline
from model_triton import KDARecoverSSMCommitContext

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference'))
from reference import reference

def graph_checks(operator,dtype,layout=None):
    origin=make_case((6,0,1),capacity=24,pages=(1,2,3),state_dtype=dtype,padded=True)
    if layout: restride(origin,layout)
    device=origin.clone('npu:0')
    for _ in range(3): operator(*device.arguments(),**device.attributes)
    torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output=operator(*device.arguments(),**device.attributes)
    results=[]
    for lengths,pages,accepted in (((6,0,1),(1,2,3),(3,3,3)),((1,5,0),(3,1,0),(0,6,99)),((0,0,0),(0,0,0),(-1,1,6))):
        case=origin.clone()
        case.tensors['query_start_loc'].copy_(torch.tensor([0,lengths[0],sum(lengths[:2]),sum(lengths)],dtype=torch.int32))
        case.tensors['state_indices'].copy_(torch.tensor(pages,dtype=torch.int32))
        case.tensors['conv_num_accepted'].copy_(torch.tensor(accepted,dtype=torch.int32))
        for name in NAMES: device.backing[name].copy_(case.backing[name])
        expected=case.clone()
        want=reference(*expected.arguments(),**expected.attributes)
        graph.replay()
        torch.npu.synchronize()
        results.append(dict(lengths=lengths,pages=pages,accepted=accepted,measurements=check(case,device,output,expected,want),passed=True))
    return results

def commit_context(case):
    d=case.tensors
    layer=SimpleNamespace(kv_cache=(d['conv_history'],d['checkpoint']),
        recoverssm_records=SimpleNamespace(correction=d['correction'],key_gate=d['key_gate'],decay_cache=d['decay_cache'],normalized_key_cache=d['normalized_key_cache']),
        A_log=d['a_log'],dt_bias=d['dt_bias'],local_num_heads=96,head_dim=128,gate_lower_bound=-5.)
    return KDARecoverSSMCommitContext.create([layer],spec_query_len=6,max_num_reqs=d['state_indices'].numel())

def commit_checks(operator,dtype):
    origin=make_case((6,6,6,6,6,6),state_dtype=dtype,padded=True,pages=(1,2,3,4,5,0))
    native,baseline=origin.clone('npu:0'),origin.clone('npu:0')
    operator(*native.arguments(),**native.attributes)
    model_baseline(*baseline.arguments(),**baseline.attributes)
    accepted=torch.tensor([0,1,2,5,6,6],dtype=torch.int32,device='npu:0')
    for current in (native,baseline):
        d=current.tensors
        context=commit_context(current)
        context.commit(accepted,d['state_indices'],d['query_start_loc'])
        torch.npu.synchronize()
    a,b=native.tensors,baseline.tensors
    assert exact(a['conv_history'].cpu(),b['conv_history'].cpu())
    assert exact(a['checkpoint'][0].cpu(),origin.tensors['checkpoint'][0])
    assert exact(a['checkpoint'][1].cpu(),origin.tensors['checkpoint'][1])
    measurements=compare_values(a['checkpoint'].cpu(),b['checkpoint'].cpu(),'checkpoint_commit')
    # Independently replay the stored BF16 decay/key and FP32 correction records.
    expected=origin.tensors['checkpoint'].clone()
    for row,count in enumerate(accepted.cpu().tolist()):
        page=int(origin.tensors['state_indices'][row])
        if not page: continue
        state=expected[page].float()
        for step in range(count):
            state=state*a['decay_cache'][row,:,step].cpu().float()[:,None,:]+a['correction'][row,:,step].cpu()[:,:,None]*a['normalized_key_cache'][row,:,step].cpu().float()[:,None,:]
        expected[page].copy_(state)
    independent=compare_values(a['checkpoint'].cpu(),expected,'checkpoint_commit_replay')
    return dict(accepted=[0,1,2,5,6,6],measurements=measurements,independent=independent,passed=True)

def errors(operator):
    source=make_case((1,)).clone('npu:0')
    result=[]
    changes=[('qkv',lambda t:t.float()),('g1',lambda t:t.squeeze(0)),('beta',lambda t:t.squeeze(0)),
             ('g2',lambda t:t[...,::2]),('conv_taps',lambda t:t[:3]),('conv_history',lambda t:t.transpose(-1,-2)),
             ('a_log',lambda t:t.bfloat16()),('dt_bias',lambda t:t.reshape(96,128)),('norm_weight',lambda t:t.half()),
             ('checkpoint',lambda t:t.transpose(-1,-2)),('query_start_loc',lambda t:t.long()),('state_indices',lambda t:t.long()),
             ('conv_num_accepted',lambda t:t.long()),('correction',lambda t:t.bfloat16()),('key_gate',lambda t:t[...,:128]),
             ('decay_cache',lambda t:t.float()),('normalized_key_cache',lambda t:t.float())]
    for name,change in changes:
        args=source.arguments()
        args[NAMES.index(name)]=change(args[NAMES.index(name)])
        try: operator(*args,**source.attributes)
        except (ValueError,RuntimeError): result.append(name)
        else: raise AssertionError(f'accepted illegal {name}')
    for keyword,value in [('lower_bound',0.),('lower_bound',-5.01),('lower_bound',float('nan')),('norm_eps',0.),('norm_eps',float('inf'))]:
        attrs=dict(source.attributes,**{keyword:value})
        try: operator(*source.arguments(),**attrs)
        except (ValueError,RuntimeError): result.append(f'{keyword}={value}')
        else: raise AssertionError(f'accepted illegal {keyword}')
    for batch in (0,17):
        invalid=make_case((1,)*batch).clone('npu:0')
        try: operator(*invalid.arguments(),**invalid.attributes)
        except ValueError as error:
            assert 'batch in [1, 16]' in str(error),str(error)
            result.append(f'batch={batch} rejected')
        else: raise AssertionError(f'accepted batch={batch}')
    args=source.arguments()
    args[0]=args[0][:,:24576].contiguous()
    try: operator(*args,**source.attributes)
    except ValueError as error:
        assert '[C,36864]' in str(error),str(error)
        result.append('H64 rejected')
    else: raise AssertionError('accepted H64 projection')
    cpu=make_case((0,),capacity=0)
    try: operator(*cpu.arguments(),**cpu.attributes)
    except ValueError: result.append('CPU empty rejected')
    else: raise AssertionError('CPU empty bypassed validation')
    return dict(rejected=result,passed=True)

if __name__=='__main__':
    torch.npu.set_device(0)
    from fla_npu.ops.ascendc import npu_glm_kda_pd_verify
    result={'errors':errors(npu_glm_kda_pd_verify),'graph':{},'commit':{}}
    print('static errors passed',flush=True)
    for dtype in (torch.float32,torch.bfloat16):
        result['graph'][str(dtype)]=graph_checks(npu_glm_kda_pd_verify,dtype)
        for layout in ('padded','permuted'):
            result['graph'][str(dtype)+'/'+layout]=graph_checks(npu_glm_kda_pd_verify,dtype,layout)
        print('graph passed',dtype,flush=True)
        result['commit'][str(dtype)]=commit_checks(npu_glm_kda_pd_verify,dtype)
        print('commit passed',dtype,flush=True)
    (ROOT/'test/evidence/native-contract.json').write_text(json.dumps(result,indent=2)+'\n')
