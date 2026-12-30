# SPDX-License-Identifier: BSD-3-Clause
"""Small analytical checks and independent comparison with the existing project oracle."""
import json
import torch
from kcp_l1_math import generate,calculate,pieces
from audit_kcp_l1 import metrics
from test_cache import oracle


def proof(c):
    torch.set_num_threads(1)
    c.update(t=3,cp=2,h=1,hv=1,partition='contiguous',layout='TND',edges=[0,4,6],
             mode='full',norm=False,sigmoid=False,initial=0,gate='external',bias=False,alpha=False,
             vk=False,scale=1.0)
    q=torch.zeros(6,1,128,dtype=torch.bfloat16)
    q[:,:,0]=1
    v=torch.arange(1,7).bfloat16().reshape(6,1,1).expand(-1,-1,128)
    for high in [True,False]:
        res=calculate(c,(q,q,v,torch.zeros_like(q),torch.ones(6,1)),{},high)
        assert torch.equal(torch.cat([r['out'] for r in res]),v)
        assert res[1]['H0'][0,0,0,0]==3 and res[1]['h'][1,0,0,0]==0
        assert res[1]['final_state'][:,0,0,0].tolist()==[4,6]
        assert res[0]['v_new'][0,0,:,0].tolist()==[1,1,1]
    print('PASS hand recurrence, reset, carry, H0, h, v_new and final_state')
    for z in (0,1):
        for vk in (0,1):
            c.update(t=66,h=1,hv=2,partition='zigzag' if z else 'contiguous',
                     edges=[0,7,86,132],norm=True,sigmoid=True,initial=2,gate='safe',bound=-5.,
                     bias=True,alpha=True,vk=vk,scale=128**-.5,dist='uniform')
            raw,opts,sig=generate(c)
            gold=calculate(c,raw,opts,True)
            seed=opts['initial_state']
            if vk:seed=seed.transpose(-1,-2)
            for r,parts in enumerate(pieces(c)):
                other=oracle(raw,c['edges'],[(a,b) for a,b,i in parts],seed,opts['has_initial_state'],
                             True,True,vk,opts['A_log'],opts['dt_bias'])
                assert len(gold[r])==len(other)==16
                for k,x in other.items():
                    torch.testing.assert_close(gold[r][k],x,rtol=1.e-11,atol=1.e-11)
    print('PASS 128 FP64 cross-checks for both partitions, masking, GVA, KV/VK')
    x=torch.zeros(5)
    assert not metrics(x,x,x.double())['bad']
    assert 'small' in metrics(x+1,x,x.double())['bad']
    assert 'nonfinite' in metrics(x+float('nan'),x,x.double())['bad']
    assert 'RMSE' in metrics(x,x+1,x.double()+1)['bad']
    print('PASS comparator controls')


if __name__=='__main__':
    import sys
    proof(json.loads(json.load(open(sys.argv[1]))[0]['inputs'][2]['range_values']))
