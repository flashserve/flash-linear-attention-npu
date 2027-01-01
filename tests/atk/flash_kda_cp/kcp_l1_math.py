# SPDX-License-Identifier: BSD-3-Clause
"""Shared input semantics; natural FP64 recurrence and separate low-precision WY reference."""
import hashlib
import math
import torch
from torch.nn import functional as F

NAMES = 'out final_state H0 aqk akk gk w qg kg v_new h q_hat k_hat q_rstd k_rstd beta_eff'.split()
FP32 = {'final_state','H0','gk','q_rstd','k_rstd','beta_eff'}


def fields(c):
    train = c['mode'] in ('full','both','recompute')
    keep = {'out'}
    if c['mode'] != 'plain':
        keep.add('final_state')
    if c['mode'] in ('full','both','h'):
        keep.add('h')
    if train:
        keep.update(['H0','aqk','akk'])
        if c['norm']:
            keep.update(NAMES[11:15])
        if c['sigmoid']:
            keep.add('beta_eff')
    if c['mode']=='full':
        keep.update(NAMES[5:10])
    return [k for k in NAMES if k in keep]


def pieces(c):
    p,t=c['cp'],c['t']
    z=c['partition']=='zigzag'
    w=t//(1+int(z))
    edges=c['edges']
    assert w>0 and (not z or t%2==0) and edges[0]==0 and edges[-1]==p*t
    assert all(a<b for a,b in zip(edges,edges[1:]))
    parts=[[] for _ in range(p)]
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        while a<b:
            part=a//w
            j=min((part+1)*w,b)
            parts[min(part,2*p-1-part) if z else part].append((a,j,i))
            a=j
    assert all(sum(b-a for a,b,_ in s)==t for s in parts)
    return parts


def digest(x):
    base = x.detach().cpu()
    dense = torch.empty(base.shape, dtype=base.dtype).copy_(base)
    return hashlib.sha256(dense.view(torch.uint8).numpy()).hexdigest()


def generate(c):
    rnd=torch.Generator().manual_seed(c['seed'])
    def draw(shape,dt='fp32'):
        dist=c['dist']
        if dist=='normal':
            x=torch.randn(shape,generator=rnd)*c['std']+c['mean']
        elif dist in ('uniform','tiny_uniform','outlier'):
            m=.001 if dist=='tiny_uniform' else 5.
            x=torch.empty(shape).uniform_(-m,m,generator=rnd)
            if dist=='outlier':
                count=max(1,x.numel()//1000)
                pos=torch.randperm(x.numel(),generator=rnd)[:count]
                x.view(-1)[pos]*=1000
        else:
            raise ValueError(dist)
        return x.to(torch.bfloat16 if dt=='bf16' else torch.float32)

    n,h,hv=c['cp']*c['t'],c['h'],c['hv']
    q,k=[draw((n,h,128),'bf16') for _ in range(2)]
    # Same external-normalization / effective-beta contract as test_cache.sample.
    if not c['norm']:
        q,k=[F.normalize(x.float(),dim=-1).bfloat16() for x in (q,k)]
    v=draw((n,hv,128),'bf16')
    g=draw(v.shape,c['g_dtype'])
    beta=draw((n,hv),c['beta_dtype'])
    if not c['sigmoid']:
        beta=beta.float().sigmoid().to(beta.dtype)
    if c['gate']=='external':
        g=F.logsigmoid(g.float()).to(g.dtype)
    opts={}
    if c['alpha']:
        opts['A_log']=draw((hv,))
    if c['bias']:
        opts['dt_bias']=draw((hv,128))
    if c['initial']:
        seeds=draw((len(c['edges'])-1,hv,128,128))
        if c['initial']==2:
            opts['has_initial_state']=torch.arange(len(seeds))%3!=1
        opts['initial_state']=seeds.transpose(-1,-2).contiguous() if c['vk'] else seeds
    raw=(q,k,v,g,beta)
    sig=hashlib.sha256(''.join(digest(x) for x in (*raw,*opts.values())).encode()).hexdigest()
    return raw,opts,sig


def calculate(c, raw, opts, high):
    # Golden applies each token in global order. Reference uses blocked prefix
    # transforms, BF16 matrix operands, FP32 accumulation and FP32 carry.
    dt=torch.float64 if high else torch.float32
    def quant(x):
        return x if high else x.bfloat16().float()
    def orient(x):
        return x.transpose(-1,-2) if c['vk'] else x
    q,k,v,g,beta=[x.to(dt) for x in raw]
    if c['norm']:
        qs,ks=[torch.rsqrt(x.square().sum(-1)+1e-6) for x in (q,k)]
        q,k=[quant(x*s[...,None]) for x,s in ((q,qs),(k,ks))]
    if c['sigmoid']:
        beta=beta.sigmoid()
    if c['gate']!='external':
        if c['bias']:
            g=g+opts['dt_bias'].to(dt)
        log_a=opts['A_log'].to(dt)[:,None] if c['alpha'] else torch.zeros((),dtype=dt)
        if c['gate']=='safe':
            # Exact zero is the midpoint, even when exp(log_a) overflows.
            z=torch.where(g==0,0.,g*log_a.exp())
            g=c['bound']*z.sigmoid()
        else:
            # Combine in the log domain. For the negative tail the relative
            # correction to exp(x) is smaller than unit roundoff.
            tail=-40 if high else -20
            log_sp=torch.where(g<tail,g,torch.log(torch.logaddexp(g,torch.zeros_like(g))))
            g=-(log_a+log_sp).exp()
    keep=fields(c)
    p,hv=c['cp'],c['hv']
    ranks=pieces(c)
    ans=[{} for _ in ranks]
    train='H0' in keep
    full='w' in keep
    for r,sections in enumerate(ranks):
        idx=torch.cat([torch.arange(a,b) for a,b,_ in sections])
        if 'q_hat' in keep:
            for name,x in zip(NAMES[11:15],(q,k,qs,ks)):
                ans[r][name]=x[idx].transpose(0,1)[None]
        if 'beta_eff' in keep:
            ans[r]['beta_eff']=beta[idx].transpose(0,1)[None]
    ratio=hv//c['h']
    q,k=[x.repeat_interleave(ratio,1) for x in (q,k)]
    scale=c['scale']
    carry=None
    def put(name,x):
        if name in keep:
            ans[r].setdefault(name,[]).append(x)
    for a,b,i,r in sorted((*part,r) for r,s in enumerate(ranks) for part in s):
        if a==c['edges'][i]:
            carry=torch.zeros(hv,128,128,dtype=dt)
            if c['initial'] and (c['initial']==1 or opts['has_initial_state'][i]):
                carry=orient(opts['initial_state'][i]).to(dt).clone()
        if c['initial'] or c['partition']=='zigzag' or a==r*c['t']:
            put('H0',orient(carry))
        for j in range(a,b,64):
            end=min(j+64,b)
            put('h',orient(carry))
            if train or not high:
                Q,K,V,G,B=[x[j:end].transpose(0,1) for x in (q,k,v,g,beta)]
                prefix=G.cumsum(1)
                # Never subtract two large accumulated prefixes. Each key
                # starts at one and sees only the steps strictly after it.
                n=end-j
                decay=G.new_zeros((hv,n,n,G.size(-1)))
                steps=G.exp()
                for row in range(n):
                    decay[:,row,row]=1.
                    if row:
                        decay[:,row,:row]=decay[:,row-1,:row]*steps[:,row,None]
                keys=K[:,None]*decay
                aqk=((Q[:,:,None]*keys).sum(-1)*scale).tril()
                lower=(K[:,:,None]*keys).sum(-1).tril(-1)*B[...,None]
                eye=torch.eye(end-j,dtype=dt).expand_as(lower)
                akk=torch.linalg.solve_triangular(eye+lower,eye,upper=False,unitriangular=True)
                put('aqk',F.pad(aqk,(0,64-end+j)))
                put('akk',F.pad(akk,(0,64-end+j)))
                if full or not high:
                    w=quant(akk)@quant(K*prefix.exp()*B[...,None])
                    kg=K*decay[:,-1]
                    qg=Q*prefix.exp()*scale
                    value=quant(akk)@quant(V*B[...,None])-quant(w)@quant(carry)
                    for name,x in zip(NAMES[5:10],(prefix,w,qg,kg,value)):
                        put(name,x)
            if high:
                for t in range(j,end):
                    decayed=carry*g[t].exp().unsqueeze(-1)
                    proj=torch.bmm(k[t,:,None,:],decayed).squeeze(1)
                    delta=beta[t,:,None]*(v[t]-proj)
                    carry=decayed+k[t,:,:,None]*delta[:,None,:]
                    put('out',torch.bmm(q[t,:,None,:],carry).squeeze(1)*scale)
            else:
                y=quant(qg)@quant(carry)+quant(aqk)@quant(value)
                put('out',y.transpose(0,1))
                carry=carry*prefix[:,-1,:,None].exp()+quant(kg).transpose(-1,-2)@quant(value)
        put('final_state',orient(carry))
    for result in ans:
        for name in keep:
            x=result[name]
            if name=='out':
                x=torch.stack(x) if high else torch.cat(x)
                if c['layout'].startswith('B'):
                    x=x[None]
            elif name in ('h','H0','final_state'):
                x=torch.stack(x)
            elif isinstance(x,list):
                x=torch.cat(x,1)[None]
            result[name]=(x if high or name in FP32 else x.bfloat16()).contiguous()
    return ans
