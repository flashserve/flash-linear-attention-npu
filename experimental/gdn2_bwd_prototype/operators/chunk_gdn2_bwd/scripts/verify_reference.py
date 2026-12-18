"""CPU proof checks for the standard-WY design; never claims NPU acceptance."""
from pathlib import Path
import importlib.util
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[5]
spec = importlib.util.spec_from_file_location('gdn2_reference', ROOT/'tests/atk/chunk_gdn2_bwd/scripts/reference.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
torch.set_num_threads(1)
torch.manual_seed(20261031)
reports = []


def check(name, actual, golden, atol=3e-9, rtol=3e-8):
    if actual.numel():
        delta=(actual-golden).abs()
        maximum=float(delta.detach().max())
        relative=float((torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(golden).clamp_min(1e-30)).detach())
        assert torch.isfinite(actual).all(), name
        torch.testing.assert_close(actual,golden,atol=atol,rtol=rtol,msg=name)
    else:
        maximum=relative=0.0
    return {'output':name,'max_abs':maximum,'relative_l2':relative}


def run_case(name, lengths, heads=1, dk=4, dv=5, packed=False, dtype=torch.float64,
             zero_gates=False, strong=False, norm=False, noncontiguous=False, optional=False):
    shape=(sum(lengths),heads,dk) if packed else (len(lengths),lengths[0],heads,dk)
    def random(last, gate=False):
        dims=(*shape[:-1],last)
        value=torch.rand(dims,dtype=torch.float64) if gate else torch.randn(dims,dtype=torch.float64)*0.15
        if noncontiguous:
            buffer=torch.zeros((*dims[:-1],last*2),dtype=torch.float64)
            buffer[...,::2]=value
            value=buffer[...,::2]
        return value.to(dtype).double().requires_grad_()
    q,k,v,b,wg,g=random(dk),random(dk),random(dv),random(dk,True),random(dv,True),random(dk,True)
    g=(-g.detach()*(25 if strong else .07)).requires_grad_()
    if zero_gates:
        b=torch.zeros_like(b,requires_grad=True)
        wg=torch.zeros_like(wg,requires_grad=True)
    h0=(torch.randn(len(lengths),heads,dk,dv,dtype=torch.float64)*.1).requires_grad_()
    dht=torch.randn_like(h0)*.1
    do=torch.randn(*shape[:-1],dv,dtype=torch.float64)*.1
    cu=torch.tensor([0,*torch.tensor(lengths).cumsum(0).tolist()],dtype=torch.int64) if packed else None
    inputs=[q,k,v,b,wg,g,h0]
    qq,kk=q,k
    qr=kr=None
    if norm:
        qr=(q.square().sum(-1,keepdim=True)+1e-6).rsqrt()
        kr=(k.square().sum(-1,keepdim=True)+1e-6).rsqrt()
        qq,kk=q*qr,k*kr
    initial=None if optional else h0
    terminal=None if optional else dht
    output,final=ref.recurrent_forward(qq,kk,v,b,wg,g,initial,scale=.37,cu_seqlens=cu)
    # Zero terms retain graph connectivity for empty sequences and omitted h0.
    loss=(output*do).sum() + (final*dht).sum() if not optional else (output*do).sum()
    loss=loss+sum(x.sum()*0 for x in inputs)
    gold=torch.autograd.grad(loss,inputs)
    with torch.no_grad():
        chunk,chunk_final,records=ref.chunk_forward(qq,kk,v,b,wg,g,initial,scale=.37,cu_seqlens=cu)
        saved=[(x['A'],x['Aqk']) for x in records]
        actual,debug=ref.backward(qq,kk,v,b,wg,g,do,initial,terminal,scale=.37,cu_seqlens=cu,
                                  saved=saved,q_rstd=qr,k_rstd=kr,return_debug=True)
    metrics=[check('forward',chunk,output),check('final_state',chunk_final,final)]
    for output_name,a,e in zip(ref.OUTPUT_NAMES,actual,gold):
        # dh0 is the derivative wrt a hypothetical zero h0 even when h0 is omitted.
        if optional and output_name=='dh0':
            continue
        metrics.append(check(output_name,a,e))
    for stage in debug:
        assert torch.count_nonzero(stage['D'].triu())==0
        torch.testing.assert_close(stage['dA'],stage['dAwrite']+stage['dAerase'])
        if stage['start']==0 and not optional:
            assert torch.isfinite(stage['tail']).all()
    if zero_gates and sum(lengths)>0:
        assert actual[3].abs().sum()>0, 'b=0 does not imply db=0'
    reports.append({'case':name,'lengths':lengths,'heads':heads,'dk':dk,'dv':dv,'metrics':metrics,'status':'PASS'})


for length in (0,1,3,63,64,65,129):
    run_case(f'dense_L{length}',[length],heads=3 if length in (1,65) else 1)
run_case('varlen_empty_and_tail',[0,1,65,0,3],heads=3,packed=True)
run_case('all_empty_packed',[0,0],heads=3,packed=True)
run_case('zero_gates',[65],zero_gates=True)
run_case('strong_decay',[65],strong=True)
run_case('norm_vjp',[65],norm=True)
run_case('strided_inputs',[7],heads=3,noncontiguous=True)
run_case('optional_h0_dht',[65],optional=True)
run_case('bf16_input_values',[65],dtype=torch.bfloat16)
run_case('device_channels_C64_tail',[65],dk=128,dv=128)

# Independent activation VJP, including trainable shared parameters.
for lower in (None,-5.0):
    x=torch.randn(2,5,3,4,dtype=torch.float64,requires_grad=True)
    a=torch.randn(3,1,dtype=torch.float64,requires_grad=True)
    bias=torch.randn(3,4,dtype=torch.float64,requires_grad=True)
    grad=torch.randn_like(x)
    y=ref.decay_from_raw(x,a,bias,lower_bound=lower)
    expected=torch.autograd.grad((y*grad).sum(),(x,a,bias))
    actual=ref.decay_vjp(x,a,bias,grad,lower_bound=lower)
    reports.append({'case':f'raw_gate_{lower}','metrics':[check(n,v,e) for n,v,e in zip(('raw','A_log','dt_bias'),actual,expected)],'status':'PASS'})

# Tied scalar beta must sum both channel-wise gate adjoints.
q,k,v=[torch.randn(1,5,1,d,dtype=torch.float64)*.2 for d in (4,4,3)]
beta=torch.rand(1,5,1,1,dtype=torch.float64,requires_grad=True)
g=-torch.rand_like(q)*.1
do=torch.randn_like(v)
b,w=beta.expand_as(q),beta.expand_as(v)
out,_=ref.recurrent_forward(q,k,v,b,w,g)
expected=torch.autograd.grad((out*do).sum(),beta)[0]
grads=ref.backward(q,k,v,b,w,g,do)
reports.append({'case':'KDA_tied_beta','metrics':[check('dbeta',grads[3].sum(-1,keepdim=True)+grads[4].sum(-1,keepdim=True),expected)],'status':'PASS'})

# Full public RAW ABI checked against token recurrence + activation autograd.
for mode in (None, -5.0):
    torch.manual_seed(57)
    q,k,v=[(torch.randn(1,65,2,4,dtype=torch.float64)*.1).requires_grad_() for _ in range(3)]
    b,w=[torch.rand_like(q).requires_grad_() for _ in range(2)]
    raw=torch.randn_like(q,requires_grad=True)
    a=torch.full((2,1),-2.,dtype=torch.float64,requires_grad=True)
    bias=torch.zeros(2,4,dtype=torch.float64,requires_grad=True)
    h=torch.randn(1,2,4,4,dtype=torch.float64,requires_grad=True)
    do=torch.randn_like(v); dht=torch.randn_like(h)
    logg=ref.decay_from_raw(raw,a,bias,lower_bound=mode)
    o,ht=ref.recurrent_forward(q,k,v,b,w,logg,h,scale=.3)
    golden=torch.autograd.grad((o*do).sum()+(ht*dht).sum(),(q,k,v,b,w,raw,h,a,bias))
    with torch.no_grad():
        _,_,rec=ref.chunk_forward(q,k,v,b,w,logg,h,scale=.3)
        saved=[(r['A'],r['Aqk']) for r in rec]
        actual=ref.gdn2_backward(q,k,v,b,w,raw,do,h,dht,saved=saved,scale=.3,
                                gate_input_mode='raw',a_log=a,dt_bias=bias,lower_bound=mode)
    reports.append({'case':f'public_RAW_{mode}','status':'PASS',
                    'metrics':[check(n,x,y) for n,x,y in zip((*ref.OUTPUT_NAMES,'dA_log','ddt_bias'),actual,golden)]})

# Prefix cache and effective beta guard STE retain the STEP/effective contract.
with torch.no_grad():
    prefix=torch.empty_like(logg)
    for start in range(0,65,64): prefix[:,start:start+64]=logg[:,start:start+64].cumsum(1)
    step=ref.gdn2_backward(q,k,v,b,w,logg,do,h,dht,saved=saved,scale=.3)
    pref=ref.gdn2_backward(q,k,v,b,w,prefix,do,h,dht,saved=saved,scale=.3,gate_input_mode='prefix')
reports.append({'case':'public_PREFIX_cache','status':'PASS',
                'metrics':[check(n,x,y) for n,x,y in zip(ref.OUTPUT_NAMES,step,pref)]})
raw_b=b.detach().requires_grad_(); effective=b.detach()*.7
ste=effective+raw_b-raw_b.detach()
out,final=ref.recurrent_forward(q.detach(),k.detach(),v.detach(),ste,w.detach(),logg.detach(),h.detach(),scale=.3)
expected=torch.autograd.grad((out*do).sum()+(final*dht).sum(),raw_b)[0]
actual=ref.backward(q.detach(),k.detach(),v.detach(),effective,w.detach(),logg.detach(),do,h.detach(),dht,scale=.3)[3]
reports.append({'case':'effective_beta_guard_identity_STE','status':'PASS','metrics':[check('db',actual,expected)]})

# Contract rejection checks.
invalid=0
for edges in ([1,2],[0,3,2],[0,4]):
    try: ref.sequence_ranges(torch.zeros(2,1,4),torch.tensor(edges))
    except ValueError: invalid+=1
    else: raise AssertionError(edges)

report={'python':sys.executable,'torch':torch.__version__,'seed':20261031,
        'kind':'CPU mathematical verification; not NPU acceptance',
        'passed_cases':len(reports),'rejected_invalid_metadata':invalid,
        'maximum_absolute_error':max(m['max_abs'] for c in reports for m in c['metrics']),
        'cases':reports}
path=Path(__file__).resolve().parents[1]/'docs/evidence/reference-verification.json'
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='cases'},ensure_ascii=False,indent=2))
