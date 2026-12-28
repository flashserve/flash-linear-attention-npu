# SPDX-License-Identifier: BSD-3-Clause
"""A3 Extended checks. Launch one worker per PE with the session environment."""
from pathlib import Path
import os, sys, types, json, math, ctypes
import hashlib
import torch
import torch_npu

root = Path(__file__).resolve().parents[3]
pkg = types.ModuleType("fla_npu")
if 'FLASH_KDA_CP_LIB' in os.environ:
    build = Path(os.environ['FLASH_KDA_CP_LIB']).resolve().parents[1]
    if (build/'tree').is_file():
        root = build.parent/(build/'tree').read_text().strip()
pkg.__path__ = [str(root / 'torch_custom/fla_npu/fla_npu')]
sys.modules['fla_npu'] = pkg
from fla_npu.cp import build_flash_kda_cp_context, flash_kda_cp
from fla_npu.cp.session import FlashKdaCpSession
from fla_npu.cp import _native

def indices(p, r, w, layout):
    if layout == 'contiguous':
        return torch.arange(r * 2*w, (r+1) * 2*w)
    return torch.arange(2*p*w).reshape(2*p, w)[[r, -1-r]].flatten()


from extended_reference import reference


def exact_inputs(idx, p, w, h, hv, edges, dtype_g, dtype_b):
    # q=k=e7. Only the 7th state row changes, and all values are exact.
    q = torch.zeros(len(idx), h, 128, dtype=torch.bfloat16)
    q[:, :, 7] = 1
    g = torch.zeros(len(idx), hv, 128, dtype=dtype_g)
    mark = (idx % (w*3+1) == 1)
    beta = mark[:, None].expand(-1, hv).to(dtype_b).contiguous()
    def values(t):
        return ((t[:, None, None]*7 + torch.arange(hv)[None, :, None]*31 +
                 torch.arange(128)[None, None, :]) % 127 - 63).bfloat16()
    starts = torch.tensor(edges)[torch.bucketize(idx, torch.tensor(edges[1:]), right=True)]
    last = idx - (idx-1) % (w*3+1)
    y = values(last)
    y[last < starts] = 0
    return [q, q.clone(), values(idx), g, beta], dict(scale=1.), y, None


def numeric(idx, p, w, h, hv, edges, dtype_g, dtype_b, mode, stage, ctx):
    torch.manual_seed(4242 + w)
    n = 2*p*w
    q, k, v = [torch.randn(n, x, 128).bfloat16() for x in (h, h, hv)]
    alpha = torch.randn(hv)*.35
    raw, logits = mode != 0, mode != 1
    g = (torch.randn(n, hv, 128) - 2.75).to(dtype_g)
    if not raw:
        g = (-g.float().exp() * .05).to(dtype_g)
    beta = torch.randn(n, hv)
    beta = (beta if logits else beta.sigmoid()).to(dtype_b)
    bound = None if mode == 1 else -5.
    opt = dict(use_qk_l2norm_in_kernel=True, use_gate_in_kernel=raw,
               use_beta_sigmoid_in_kernel=logits, lower_bound=bound if raw else None)
    if raw:
        opt['A_log'] = alpha.npu()
    bias = None
    if raw and stage >= 38:
        bias = torch.randn(hv, 128)
        opt['dt_bias'] = (bias if logits else bias.flatten()).npu()
    batch = [q, k, v, g, beta]
    cuts = [int(idx[i-1])+1 for i in ctx.metadata.cu_seqlens[1:]]
    seeds = mask = None
    if stage == 40 and "joint" in sys.argv[1]:
        seeds = torch.randn(len(edges)-1, hv, 128, 128) * .125
        mask = torch.arange(len(seeds)) % 3 != 1
        seeds[~mask] = float("nan")
        seed = seeds if logits else seeds.transpose(-1, -2)
        opt.update(initial_state=seed.contiguous().npu(), has_initial_state=mask.npu())
    gold, states = reference(*batch, edges, raw=raw, bound=bound, logits=logits, alpha=alpha,
                             bias=bias, seeds=seeds, mask=mask, cuts=set(cuts))
    state = torch.stack([states[i] for i in cuts])
    if stage >= 40:
        opt.update(output_final_state=True,state_v_first=not logits)
        if not logits:
            state = state.transpose(-1,-2)
    return [x[idx] for x in batch], opt, gold[idx], state



def seeded(idx,p,w,h,hv,edges,ctx,choice,stage):
    # Each seed is nonsymmetric. With effective beta=0 and g=0 the
    # recurrence is identity. Both state axes and all heads are observable.
    n = len(edges)-1
    m = ctx.metadata
    ids = list(m.local_seg_seq_ids)
    starts = [sid for sid, off in zip(ids,m.cu_seqlens) if edges[sid] == int(idx[off])]
    data = ((torch.arange(n*hv*128*128).reshape(n,hv,128,128)*3 +
             torch.arange(n)[:,None,None,None]*7) % 61 - 30).float()
    mask = (torch.arange(n)%3!=1) if choice != 2 else torch.zeros(n,dtype=torch.bool)
    if not choice:
        mask.fill_(True)
    clean = data.clone()
    clean[~mask] = 0
    data[~mask] = float('nan')
    seed = (data if choice in (0,1) else data[starts]).contiguous()
    vk = stage >= 40 and choice in (0,1,3)
    if vk:
        seed = seed.transpose(-1,-2).contiguous()
    opt = dict(initial_state=seed.npu(),scale=1.,state_v_first=vk,output_final_state=stage>=40)
    if choice:
        opt['has_initial_state']=(mask if choice in (2,3) else mask[starts]).npu()
    q = torch.zeros(len(idx),h,128,dtype=torch.bfloat16)
    rows = (idx*7) % 128
    q[torch.arange(len(idx)),:,rows] = 1
    seq = torch.bucketize(idx,torch.tensor(edges[1:]),right=True)
    gold = clean[seq,:,rows,:].bfloat16()
    v = torch.zeros(len(idx),hv,128,dtype=torch.bfloat16)
    batch = [q,q.clone(),v,v.clone(),v[...,0].contiguous()]
    return batch,opt,gold,(clean[ids].transpose(-1,-2) if vk else clean[ids])


def mixed(idx,p,w,h,hv,edges,ctx,choice,stage):
    # A request carries H across the partition, regularly replacing one
    # complete row. Errors in earlier or later shards cannot cancel.
    base,opt,_,_ = seeded(idx,p,w,h,hv,edges,ctx,choice,stage)
    q,k,v,g,b = base
    n=len(edges)-1
    init = ((torch.arange(n*hv*128*128).reshape(n,hv,128,128)*3 +
             torch.arange(n)[:,None,None,None]*7) % 61 - 30).float()
    if choice:
        init[torch.arange(n)%3==1] = 0
    if choice == 2:
        init.zero_()
    step = w+3
    def val(t):
        return ((t[:,None,None]*5 + 7*torch.arange(hv)[None,:,None] +
                 torch.arange(128)[None,None,:]) % 113-56).bfloat16()
    q.zero_()
    q[:,:,7] = 1
    k.copy_(q)
    v=val(idx)
    b=(idx%step==2)[:,None].expand(-1,hv).contiguous()
    b=b.to(torch.float32 if choice%2 else torch.bfloat16)
    if choice%2==0:
        g=g.float()
    seq=torch.bucketize(idx,torch.tensor(edges[1:]),right=True)
    last=idx-(idx-2)%step
    gold=val(last)
    unseen=last<torch.tensor(edges)[seq]
    gold[unseen]=init[seq[unseen],:,7,:].bfloat16()
    cuts=torch.tensor(ctx.metadata.cu_seqlens[1:])-1
    states=init[list(ctx.local_seg_seq_ids)]
    states[:,:,7,:]=gold[cuts].float()
    if opt['state_v_first']:
        states=states.transpose(-1,-2)
    return [q,k,v,g,b],opt,gold,states


def chained(ctx,s,idx,hv,vk):
    # Same session and context, change the mask and seed in between.
    q=torch.zeros(hv,len(idx),128,dtype=torch.bfloat16)
    q[:,:,7]=1
    g=torch.zeros_like(q)
    z=torch.zeros_like(q[...,0])
    v=torch.ones_like(q)*13
    inputs=[t.npu() for t in (q,q.clone(),v,g,z)]
    seed=torch.zeros(1,hv,128,128,dtype=torch.float32).npu()
    mask=torch.ones(1,dtype=torch.bool).npu()
    def call(args,**kwargs):
        return flash_kda_cp(*args,layout='NTD',cp_context=ctx,scale=1.,**kwargs)
    legacy=call(inputs)
    init=call([*inputs[:4],torch.ones_like(inputs[4])],output_final_state=True,state_v_first=vk)
    # For a single dense request every shard ends with the same H.
    replay=call(inputs,initial_state=init.final_state[:1],output_final_state=True,state_v_first=vk)
    seed.copy_(init.final_state[:1])
    seeded_out=call(inputs,initial_state=seed,has_initial_state=mask,state_v_first=vk)
    seed.fill_(float('nan'))
    mask.fill_(False)
    reset=call(inputs,initial_state=seed,has_initial_state=mask,state_v_first=vk)
    again=call(inputs)
    torch.npu.synchronize()
    s.check_completion()
    assert torch.equal(legacy.out.cpu(),again.out.cpu()) and not legacy.out.cpu().count_nonzero()
    assert torch.all(replay.out.cpu()==13) and torch.equal(init.final_state.cpu(),replay.final_state.cpu())
    assert torch.equal(seeded_out.out.cpu(),replay.out.cpu()) and torch.equal(reset.out.cpu(),legacy.out.cpu())


def suite(p, stage, quick):
    if stage == 40 and "joint" in sys.argv[1]:
        for w, h, hv in [(33, 1, 3), (65, 2, 8)]:
            n = 2*p*w
            for edges in ([0, n], [0, 1, w+1, p*w+5, n-1, n]):
                for a in range(4):
                    for mode in range(3):
                        yield w, h, hv, edges, a, mode
        return
    if stage >= 40:
        for w,h,hv in [(1,1,1),(31,1,3),(32,2,4),(65,1,8),(128,4,24),(2048,1,2),(5121,1,1),(16385,1,1)]:
            if quick and w>2048:
                continue
            n=p*2*w
            for choice in (0,1,2,3):
                edges = [0,n] if choice == 0 else ([0,p*w,n] if choice == 2 else
                         sorted(set([0,1,w+1,p*w+1,n-1,n])))
                yield w,h,hv,edges,choice,-3
    if stage >= 39:
        for w,h,hv in [(1,1,1),(33,2,4),(64,1,8),(65,2,24),(2048,1,2),(5121,1,1)]:
            n = p*2*w
            for choice in range(4):
                edges = [0,n] if choice == 0 or w == 1 else (
                    [0,p*w,n] if choice == 2 else sorted(set([0,1,w+1,p*w+1,n-1,n])))
                yield w,h,hv,edges,choice,-2
    for w, h, hv, packed in [(31, 1, 3, True), (64, 2, 4, False), (65, 1, 2, True)]:
        n = 2*p*w
        edges = [0, 1, w-1, p*w+3, n-1, n] if packed else [0, n]
        for a in range(4):
            for mode in range(3):
                if p > 8 and (mode != a%3 or w != 31):
                    continue
                yield w, h, hv, edges, a, mode
    for w,h,hv in [(1,1,1), (33,3,6), (128,4,8), (257,4,24), (1024,1,1),
                    (2048,1,3), (5121,1,1), (8193,1,1), (129,1,25), (65,4,128)]:
        n = 2*p*w
        if quick and w > 1024:
            continue
        for a in (1,2,3):
            yield w, h, hv, [0,n], a, -1
    if not quick:
        for hv in range(1,129):
            yield 3, 1, hv, [0,1,3*p,6*p], 1+hv%3, -1


def invalid_options(session, world, pe):
    ctx = build_flash_kda_cp_context([0, 8*world], session=session)
    q = torch.zeros(1, 8, 128, dtype=torch.bfloat16).npu()
    b = torch.zeros(1, 8, dtype=torch.bfloat16).npu()
    initial = torch.zeros(1, 1, 128, 128).npu()
    invalid = [
        (torch.zeros(1,8,128,dtype=torch.float16).npu(), b, {}), (q, torch.zeros(1,8,dtype=torch.float16).npu(), {}),
        (q, b, dict(initial_state=q)), (q, b, dict(initial_state=torch.zeros_like(initial.cpu(),dtype=torch.bfloat16).npu())),
        (q, b, dict(initial_state=initial, has_initial_state=b)),
        (q, b, dict(has_initial_state=torch.ones(1,dtype=torch.bool).npu())),
        (q, b, dict(use_gate_in_kernel=True, lower_bound=-5., dt_bias=q)),
        (q, b, dict(use_gate_in_kernel=True, lower_bound=-5., dt_bias=torch.zeros(1,8).npu())),
        (q, b, dict(output_final_state=1)), (q, b, dict(state_v_first=0)),
    ]
    for gate, beta, opts in invalid:
        try:
            flash_kda_cp(q, q, q, gate, beta, layout="NTD", cp_context=ctx, **opts)
        except ValueError:
            continue
        raise AssertionError("invalid Extended option accepted")
    print("REJECTED", pe, len(invalid), flush=True)


def tensor_digest(*values):
    h = hashlib.sha256()
    for t in values:
        if t is not None:
            h.update(t.contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def grid(session, world, rank, pe, path):
    """Analytic oracle on the original lengths, GVA and global boundaries.

    At a marked token beta=1 replaces row 7 with a small integer vector.
    All other steps keep that row. Compute the last mark from the global
    position, independently of the Host fragments and their visit order.
    Compute expected columns a few heads at a time on long sequences.
    """
    cases = [json.loads(line) for line in path.open()]
    success = True
    seq = 0
    for case in cases:
        t, h, v = case["t_local"], case["H"], case["hv"]
        edges = case["global_cu_seqlens_int64"]
        assert case["cp"] == world and case["rank_to_pe"][rank] == pe
        for layout in ("contiguous", "zigzag"):
            if layout == "zigzag" and t % 2:
                try:
                    build_flash_kda_cp_context(edges, session=session, partition_layout=layout)
                except ValueError as err:
                    assert "divisible" in str(err)
                    print("ODD", case["case_id"], flush=True)
                    continue
                raise AssertionError("unequal halves accepted")
            ctx = build_flash_kda_cp_context(edges, session=session, partition_layout=layout)
            idx = torch.arange(rank*t, (rank+1)*t) if layout == "contiguous" else indices(world,rank,t//2,layout)
            period = 3*t//2+1
            first = torch.tensor(edges)[torch.bucketize(idx, torch.tensor(edges[1:]), right=True)]
            last = idx - (idx-1) % period
            # Only plain contiguous transfers on the device. Some standalone
            # OPPs do not register the framework's strided InplaceCopy.
            mark = (idx % period == 1).bfloat16()
            unit = torch.zeros(128,dtype=torch.bfloat16)
            unit[7] = 1
            q = unit.expand(h,t,128).contiguous().npu()
            g = torch.zeros(v,t,128,dtype=torch.bfloat16).npu()
            b = mark.expand(v,-1).contiguous().npu()
            val = torch.empty(v,t,128,dtype=torch.bfloat16)
            def columns(pos, start, end):
                base = ((pos * 7) % 127).int()[None,:,None]
                offset = 31*torch.arange(start,end,dtype=torch.int32)[:,None,None]
                return ((base+offset+torch.arange(128,dtype=torch.int32))%127-63).bfloat16()
            step = max(1, min(16, 262144 // t))
            for i in range(0,v,step):
                j = min(i+step,v)
                val[i:j].copy_(columns(idx,i,j))
            val = val.npu()
            y = flash_kda_cp(q,q,val,g,b,layout="NTD",cp_context=ctx,scale=1.).out.cpu()
            session.check_completion()
            ok = True
            for i in range(0,v,step):
                j = min(i+step,v)
                actual = y[:,i:j].transpose(0,1)
                expect = columns(last,i,j)
                expect[:,last < first] = 0
                if not torch.equal(actual,expect):
                    if ok:
                        torch.save(dict(actual=actual,expected=expect,case=case,head=i),
                                   f"grid{pe}_{seq}_{layout}.pt")
                    ok = False
            print("GRID", case["case_id"], layout, ok, flush=True)
            print("CHECK",json.dumps([pe,rank,seq,layout,t,h,v,-4,0,None,None,ok,0 if ok else 1]),flush=True)
            seq += 1
            success &= ok
            del q, g, val, y, b
    return success


def check_ext(s,p,r,pe):
    stage = int(sys.argv[1][:2])
    if "joint" in sys.argv[1]:
        invalid_options(s, p, pe)
    success = True
    for j,(w,h,hv,edges,a,mode) in enumerate(suite(p,stage,'quick' in sys.argv[1])):
        for layout in ['contiguous','zigzag']:
            idx = indices(p, r, w, layout)
            ctx = build_flash_kda_cp_context(edges,session=s,partition_layout=layout)
            types = [torch.float32 if a&bit else torch.bfloat16 for bit in (1,2)]
            batch,opt,gold,state = (exact_inputs(idx,p,w,h,hv,edges,*types) if mode < 0 else
                                    numeric(idx,p,w,h,hv,edges,*types,mode,stage,ctx))
            if mode == -3:
                batch,opt,gold,state = mixed(idx,p,w,h,hv,edges,ctx,a,stage)
            if mode == -2:
                batch,opt,gold,state = seeded(idx,p,w,h,hv,edges,ctx,a,stage)
            order = ['BNSD','NTD','BSND','TND'][j%4]
            def orient(x):
                if order in ('BNSD','NTD'):
                    x = x.transpose(0,1).contiguous()
                return (x[None] if order.startswith('B') else x).npu()
            args = [orient(x) for x in batch]
            if not pe:
                print('CASE',j,layout,order,w,h,hv,mode,a,flush=True)
            pair=[flash_kda_cp(*args,layout=order,cp_context=ctx,**opt) for _ in range(2)]
            y,dup=[x.out.cpu() for x in pair]
            s.check_completion()
            stable=torch.equal(y,dup)
            y=y.reshape_as(gold)
            rel=float((y.double()-gold.double()).norm()/gold.double().norm().clamp_min(1e-40))
            finite=bool(y.isfinite().all())
            ok=finite and stable and math.isfinite(rel) and (mode>=0 or torch.equal(y,gold))
            fs = None
            if opt.get('output_final_state'):
                fs, duplicate = [x.final_state.cpu() for x in pair]
                delta = float((fs.double()-state.double()).norm()/state.double().norm().clamp_min(1e-40))
                print("STATE",j,layout,delta,flush=True)
                ok = (ok and fs.dtype == torch.float32 and fs.shape == state.shape and
                      torch.equal(fs,duplicate) and math.isfinite(delta) and
                      (mode >= 0 or torch.equal(fs,state)))
                if not ok:
                    torch.save(dict(actual=fs,expected=state,edges=edges),f'state{pe}_{j}_{layout}.pt')
            else:
                ok = ok and all(x.final_state is None for x in pair)
            if not ok:
                success=False
                torch.save(dict(actual=y,expected=gold,edges=edges),f'fail{pe}_{j}_{layout}.pt')
            if mode >= 0:
                print('FINGER', j, layout, tensor_digest(*batch), tensor_digest(gold,state),
                      tensor_digest(y), tensor_digest(fs), flush=True)
            print('CHECK',json.dumps([pe,r,j,layout,w,h,hv,mode,a,stable,finite,ok,rel]),flush=True)
    if stage >= 40:
        for layout in ('contiguous','zigzag','contiguous'):
            idx = indices(p,r,65,layout)
            ctx = build_flash_kda_cp_context([0,130*p],session=s,partition_layout=layout)
            for vk in (False,True):
                chained(ctx,s,idx,8,vk)
        print('REPLAY',pe,flush=True)
    return success

def run():
    p=int(os.environ['WORLD_SIZE'])
    pe=int(os.environ['RANK'])
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    cap = int(sys.argv[2])
    rt=ctypes.CDLL("libascendcl.so")
    stream=ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    for typ in (102,201):
        count=ctypes.c_int64()
        assert rt.aclrtGetDeviceInfo(torch.npu.current_device(),typ,ctypes.byref(count))==0
        if not pe: print("RES",typ,count.value,flush=True)
    if cap:
        quota=cap if not ('mixed' in sys.argv[1] and pe) else 0
        if quota:
            for k,val in enumerate([quota,quota*2]):
                assert rt.aclrtSetStreamResLimit(stream,k,val)==0
                got=ctypes.c_uint32()
                assert rt.aclrtGetStreamResLimit(stream,k,ctypes.byref(got))==0 and got.value==val
    path=Path.cwd()/('shmem'+str(pe))
    path.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(path),SHMEM_LOG_LEVEL='WARN')
    dataset = None
    if sys.argv[1].startswith('grid'):
        dataset = build.parent / (sys.argv[1]+'.jsonl')
        with dataset.open() as f:
            first = json.loads(next(f))
        order, hosts = first['rank_to_pe'], first['host_by_pe']
    else:
        order = [i^1 if 'perm' in sys.argv[1] else i for i in range(p)]
        hosts = [i//min(16,p) for i in range(p)]
    perm = order != list(range(p)) or hosts != [i//min(16,p) for i in range(p)]
    r=order.index(pe)
    width=min(16,p)
    if perm:
        # Supply a genuine nonidentity topology to the public native session.
        original=_native.library
        def mapped():
            lib=original()
            open_session=lib.FlashKdaCpOpen
            def open_with_pe(ptr,endpoint,stream):
                a=(_native.I*p)(*order)
                host_table=(_native.I*p)(*hosts)
                topology=_native.Topology(p,r,a,host_table)
                return open_session(ctypes.byref(topology),endpoint,stream)
            lib.FlashKdaCpOpen=open_with_pe
            return lib
        _native.library=mapped
    public = 'public_' in sys.argv[1]
    if public:
        import torch.distributed as dist
        from fla_npu.cp import create_flash_kda_cp_session
        dist.init_process_group("gloo")
        for bad in (0,129,True):
            try:
                create_flash_kda_cp_session(cp_group=dist.group.WORLD, num_heads=bad)
            except ValueError:
                continue
            raise AssertionError("invalid session capacity accepted")
        s=create_flash_kda_cp_session(cp_group=dist.group.WORLD, num_heads=int(sys.argv[1].split('_')[1]),
                                      local_world_size=width, strict_agree=True)
    else:
        s=FlashKdaCpSession(None,r,p,width,128,None,False,os.environ['BOOTSTRAP'])
    success=True
    try:
        assert 2<=p<=64
        success = grid(s,p,r,pe,dataset) if dataset else check_ext(s,p,r,pe)
    finally:
        s.close()
        if public:
            dist.destroy_process_group()
    if not success:
        raise AssertionError('Extended output validation failed')
    print('validated',pe,flush=True)
if __name__=='__main__':run()
