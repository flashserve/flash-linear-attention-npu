"""A5 ordinary RecoverSSM Verify: one CATLASS DSL mixed-core kernel.

The stage parameter is a development observation switch, never a public API.
"""
import catlass.tla as tla

UP = tla.params.CastParams()
DOWN = tla.params.CastParams(round_mode=tla.params.RoundMode.CAST_RINT,
                             sat_mode=tla.params.SatMode.NOSAT)
UNPACK = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
PACK = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
SCALAR_LOAD = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
SCALAR_STORE = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32)
SCALAR_BF16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)


@tla.jit
def flat(pointer, size):
    return tla.make_tensor(pointer, tla.make_layout(tla.make_shape(size), tla.make_stride(1)))


@tla.jit
def matrix(pointer, rows, columns, stride):
    return tla.make_tensor(pointer, tla.make_layout(tla.make_shape(rows, columns), tla.make_stride(stride, 1)))


@tla.jit
def load_f32(pointer):
    return flat(pointer, 64).load()


@tla.jit
def load_bf16(pointer):
    return flat(pointer, 64).load(UNPACK).to(tla.Float32, UP)


@tla.jit
def save_bf16(pointer, value):
    flat(pointer, 64).store(value.to(tla.BFloat16, DOWN), PACK)


@tla.jit
def sum64(value, mask):
    return value.reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)


@tla.jit
def stage0(qkv, raw_g, taps, history, a_log, bias, kg, decay_cache, normalized_key,
           workspace, ctx, io, probe_buf, record_buf, row, head, page, begin,
           length, accepted, hp, hr, slot_base, local_head, half, lower, fp32_state: tla.Constexpr):
    """S0: DMA packed inputs, then one SIMD region for convolution/QK/probes."""
    selected = accepted.to(tla.Int64) - tla.Int64(1)
    if selected < tla.Int64(0):
        selected = tla.Int64(0)
    if selected > tla.Int64(5):
        selected = tla.Int64(5)
    # io first 8 KiB is BF16 input/tap storage; next 512 B holds FP32 bias.
    for field in tla.range_constexpr(2):
        raw = io + field * 1152
        weight = io + 2304 + field * 512
        tla.copy(matrix(raw, 3, 128, 128),
                 matrix(history.ptr + page.to(tla.Int64)*hp + selected.to(tla.Int64)*hr + (field*64+head)*128,
                        3, 128, hr))
        tla.copy(matrix(raw+384, length, 128, 128),
                 matrix(qkv.ptr + begin.to(tla.Int64)*tla.Int64(24576) + (field*64+head)*128, length, 128, 24576))
        tla.copy(matrix(weight, 4, 128, 128), matrix(taps.ptr+(field*64+head)*128, 4, 128, 24576))
    tla.copy(matrix(io+3328, length, 128, 128),
             matrix(raw_g.ptr + begin.to(tla.Int64)*tla.Int64(8192)+head*128, length, 128, 8192))
    bias_ub = tla.recast_ptr(io+4096, dtype=tla.Float32)
    tla.copy(flat(bias_ub, 128), flat(bias.ptr+head*128, 128))
    tla.pipe_barrier(tla.pipes.ALL)
    # Preserve raw rows, not the converted convolution output. S2 owns writeback.
    old_raw = tla.recast_ptr(ctx+3328, dtype=tla.BFloat16)
    tla.copy(flat(old_raw, 256), flat(io+128, 256))
    tla.copy(flat(old_raw+256, 256), flat(io+1152+128, 256))
    scale = a_log[head]
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode='simd'):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        zero = tla.full(0., tla.Float32)
        one = tla.full(1., tla.Float32)
        lane0 = tla.full(0, tla.Int32)
        negative_a = tla.sub(zero, tla.exp(tla.full(scale, tla.Float32)))
        low = tla.full(lower, tla.Float32)
        for field in tla.range_constexpr(2):
            for side in tla.range_constexpr(2):
                base = io + field*1152 + side*64
                weights = io + 2304 + field*512 + side*64
                p0 = load_bf16(base)
                p1 = load_bf16(base+128)
                p2 = load_bf16(base+256)
                w0 = load_bf16(weights)
                w1 = load_bf16(weights+128)
                w2 = load_bf16(weights+256)
                w3 = load_bf16(weights+384)
                for token in tla.range(0, length, 1):
                    x = load_bf16(base+(token+3)*128)
                    z = tla.add(tla.add(tla.add(tla.mul(p0,w0), tla.mul(p1,w1)), tla.mul(p2,w2)), tla.mul(x,w3))
                    silu = tla.div(z, tla.add(one, tla.exp(tla.sub(zero,z))))
                    rounded = silu.to(tla.BFloat16, DOWN).to(tla.Float32, UP)
                    flat(ctx+field*768+token*128+side*64,64).store(rounded)
                    if tla.const_expr(field == 1):
                        save_bf16(record_buf+token*128+side*64,rounded)
                    p0,p1,p2 = p1,p2,x
        tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
        prefix0 = one
        prefix1 = one
        # Physical probe padding must be zero for both state formats.
        for tile in tla.range(0,32 if fp32_state else 64,1):
            if tla.const_expr(fp32_state):
                flat(probe_buf+tile*64,64).store(zero)
            else:
                save_bf16(probe_buf+tile*64,zero)
        for token in tla.range(0,length,1):
            q0,q1 = load_f32(ctx+token*128),load_f32(ctx+token*128+64)
            k0,k1 = load_f32(ctx+768+token*128),load_f32(ctx+768+token*128+64)
            qsum = tla.gather(tla.add(sum64(tla.mul(q0,q0),mask),sum64(tla.mul(q1,q1),mask)),lane0)
            ksum = tla.gather(tla.add(sum64(tla.mul(k0,k0),mask),sum64(tla.mul(k1,k1),mask)),lane0)
            qi = tla.div(tla.full(0.08838834764831845,tla.Float32),tla.sqrt(tla.where(tla.cmp(qsum,0.,mode='le'),one,qsum)))
            ki = tla.div(one,tla.sqrt(tla.where(tla.cmp(ksum,0.,mode='le'),one,ksum)))
            q0,q1,k0,k1 = tla.mul(q0,qi),tla.mul(q1,qi),tla.mul(k0,ki),tla.mul(k1,ki)
            flat(ctx+token*128,64).store(q0)
            flat(ctx+token*128+64,64).store(q1)
            flat(ctx+768+token*128,64).store(k0)
            flat(ctx+768+token*128+64,64).store(k1)
            g0 = tla.add(load_bf16(io+3328+token*128),load_f32(bias_ub))
            g1 = tla.add(load_bf16(io+3328+token*128+64),load_f32(bias_ub+64))
            d0 = tla.exp(tla.div(low,tla.add(one,tla.exp(tla.mul(negative_a,g0)))))
            d1 = tla.exp(tla.div(low,tla.add(one,tla.exp(tla.mul(negative_a,g1)))))
            flat(ctx+1536+token*128,64).store(d0)
            flat(ctx+1536+token*128+64,64).store(d1)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
            save_bf16(record_buf+768+token*128,d0)
            save_bf16(record_buf+768+token*128+64,d1)
            save_bf16(record_buf+1536+token*128,k0)
            save_bf16(record_buf+1536+token*128+64,k1)
            prefix0,prefix1 = tla.mul(prefix0,d0),tla.mul(prefix1,d1)
            for kind in tla.range_constexpr(2):
                z0,z1 = zero,zero
                if tla.const_expr(kind == 0):
                    z0,z1 = tla.mul(prefix0,k0),tla.mul(prefix1,k1)
                else:
                    z0,z1 = tla.mul(prefix0,q0),tla.mul(prefix1,q1)
                if tla.const_expr(fp32_state):
                    flat(probe_buf+(token*2+kind)*128,64).store(z0)
                    flat(probe_buf+(token*2+kind)*128+64,64).store(z1)
                else:
                    hi0,hi1 = z0.to(tla.BFloat16,DOWN),z1.to(tla.BFloat16,DOWN)
                    flat(probe_buf+(token*4+kind*2)*128,64).store(hi0,PACK)
                    flat(probe_buf+(token*4+kind*2)*128+64,64).store(hi1,PACK)
                    save_bf16(probe_buf+(token*4+kind*2+1)*128,tla.sub(z0,hi0.to(tla.Float32,UP)))
                    save_bf16(probe_buf+(token*4+kind*2+1)*128+64,tla.sub(z1,hi1.to(tla.Float32,UP)))
            diag = tla.add(sum64(tla.mul(q0,k0),mask),sum64(tla.mul(q1,k1),mask))
            flat(ctx+3072+64+token*8+token,1).store(diag,SCALAR_STORE)
            ratio0,ratio1 = one,one
            for backward in tla.range(0,token,1):
                previous = token-1-backward
                ratio0 = tla.mul(ratio0,load_f32(ctx+1536+(previous+1)*128))
                ratio1 = tla.mul(ratio1,load_f32(ctx+1536+(previous+1)*128+64))
                old0 = tla.mul(load_f32(ctx+768+previous*128),ratio0)
                old1 = tla.mul(load_f32(ctx+768+previous*128+64),ratio1)
                ck = tla.add(sum64(tla.mul(k0,old0),mask),sum64(tla.mul(k1,old1),mask))
                cq = tla.add(sum64(tla.mul(q0,old0),mask),sum64(tla.mul(q1,old1),mask))
                flat(ctx+3072+token*8+previous,1).store(ck,SCALAR_STORE)
                flat(ctx+3072+64+token*8+previous,1).store(cq,SCALAR_STORE)
    tla.pipe_barrier(tla.pipes.ALL)
    probe_gm = tla.recast_ptr(workspace.ptr+slot_base+local_head*8192,dtype=tla.Float32 if fp32_state else tla.BFloat16)
    tla.copy(matrix(probe_gm+half*64,16 if fp32_state else 32,64,128),
             matrix(probe_buf+half*64,16 if fp32_state else 32,64,128))
    record_offset = row.to(tla.Int64)*tla.Int64(49152)+head.to(tla.Int64)*tla.Int64(768)
    tla.copy(matrix(kg.ptr+record_offset*tla.Int64(2)+half*64,length,64,256),matrix(record_buf+half*64,length,64,128),cache_policy=tla.params.CachePolicy.DISABLE)
    tla.copy(matrix(decay_cache.ptr+record_offset+half*64,length,64,128),matrix(record_buf+768+half*64,length,64,128),cache_policy=tla.params.CachePolicy.DISABLE)
    tla.copy(matrix(normalized_key.ptr+record_offset+half*64,length,64,128),matrix(record_buf+1536+half*64,length,64,128),cache_policy=tla.params.CachePolicy.DISABLE)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def vector_set(flag0,flag1,slot,half,pipe:tla.Constexpr):
    if slot == 0:
        if half == 0:
            tla.cross_core_set_flag(flag0,pipe,aiv_id=0)
        else:
            tla.cross_core_set_flag(flag0,pipe,aiv_id=1)
    else:
        if half == 0:
            tla.cross_core_set_flag(flag1,pipe,aiv_id=0)
        else:
            tla.cross_core_set_flag(flag1,pipe,aiv_id=1)


@tla.jit
def vector_wait(flag0,flag1,slot,half,pipe:tla.Constexpr):
    if slot == 0:
        if half == 0:
            tla.cross_core_wait_flag(flag0,pipe,aiv_id=0)
        else:
            tla.cross_core_wait_flag(flag0,pipe,aiv_id=1)
    else:
        if half == 0:
            tla.cross_core_wait_flag(flag1,pipe,aiv_id=0)
        else:
            tla.cross_core_wait_flag(flag1,pipe,aiv_id=1)


@tla.jit
def cube_wait(flag0,flag1,slot,pipe:tla.Constexpr):
    if slot == 0:
        tla.cross_core_wait_flag(flag0,pipe,aiv_id=0)
        tla.cross_core_wait_flag(flag0,pipe,aiv_id=1)
    else:
        tla.cross_core_wait_flag(flag1,pipe,aiv_id=0)
        tla.cross_core_wait_flag(flag1,pipe,aiv_id=1)


@tla.jit
def cube_set(flag0,flag1,slot,pipe:tla.Constexpr):
    if slot == 0:
        tla.cross_core_set_flag(flag0,pipe,aiv_id=0)
        tla.cross_core_set_flag(flag0,pipe,aiv_id=1)
    else:
        tla.cross_core_set_flag(flag1,pipe,aiv_id=0)
        tla.cross_core_set_flag(flag1,pipe,aiv_id=1)


@tla.jit
def wait_three(f0,f1,f2,slot):
    if slot == 0:
        tla.wait_flag(f0)
    elif slot == 1:
        tla.wait_flag(f1)
    else:
        tla.wait_flag(f2)


@tla.jit
def set_three(f0,f1,f2,slot):
    if slot == 0:
        tla.set_flag(f0)
    elif slot == 1:
        tla.set_flag(f1)
    else:
        tla.set_flag(f2)


@tla.jit
def prefetch_state(checkpoint,starts,pages,l1_state,work,n,sp,sh,page_stride,reuse_cache:tla.Constexpr):
    row = work//32
    page = pages[row.to(tla.Int64)*page_stride]
    if page > 0 and starts[row+1] > starts[row]:
        for local_head in tla.range_constexpr(2):
            head = (work%32)*2+local_head
            source = tla.make_tensor(checkpoint.ptr+page.to(tla.Int64)*sp+head.to(tla.Int64)*sh,
                                    tla.make_layout(tla.make_shape(128,128),tla.make_stride(1,128),layoutTag=tla.arch.ColumnMajor))
            destination = tla.make_tensor_like(l1_state+((n%3)*2+local_head)*16384,source,tla.arch.nZ)
            tla.copy(destination,source,cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)


@tla.jit
def observe_result(output,results,starts,pages,n,core,half,page_stride,rows:tla.Constexpr):
    work = core+n*tla.arch.block_num()
    row = work//32
    page = pages[row.to(tla.Int64)*page_stride]
    if page > 0 and starts[row+1] > starts[row]:
        for local_head in tla.range_constexpr(2):
            head = (work%32)*2+local_head
            destination = output.ptr+(row.to(tla.Int64)*tla.Int64(64)+head.to(tla.Int64))*tla.Int64(rows*128)+half*64
            tla.copy(matrix(destination,rows,64,128),matrix(results+((n%2)*2+local_head)*rows*64,rows,64,64))


@tla.jit
def stage2_solve(qkv,beta,g2,taps,history,gamma,correction,workspace,ctx,io,result,
                 row,head,page,begin,length,accepted,hp,hr,slot_base,local_head,half,
                 fp32_state:tla.Constexpr,reuse_cache:tla.Constexpr, coalesce_history:tla.Constexpr):
    selected = accepted.to(tla.Int64)-tla.Int64(1)
    if selected < tla.Int64(0):
        selected = tla.Int64(0)
    if selected > tla.Int64(5):
        selected = tla.Int64(5)
    vchannel = 16384+head*128+half*64
    tla.copy(matrix(io,3,64,64),matrix(history.ptr+page.to(tla.Int64)*hp+selected*hr+vchannel,3,64,hr))
    tla.copy(matrix(io+192,length,64,64),matrix(qkv.ptr+begin.to(tla.Int64)*tla.Int64(24576)+vchannel,length,64,24576))
    tla.copy(matrix(io+576,4,64,64),matrix(taps.ptr+vchannel,4,64,24576))
    gate = tla.recast_ptr(ctx+1024,dtype=tla.BFloat16)
    tla.copy(matrix(gate,length,64,64),matrix(g2.ptr+begin.to(tla.Int64)*tla.Int64(8192)+head*128+half*64,length,64,8192))
    tla.copy(matrix(io+832,length,1,16),matrix(beta.ptr+begin.to(tla.Int64)*tla.Int64(64)+head,length,1,64))
    tla.copy(flat(ctx+1280,64),flat(gamma.ptr+half*64,64))
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode='simd'):
        zero,one = tla.full(0.,tla.Float32),tla.full(1.,tla.Float32)
        mask = tla.create_mask(pattern=tla.mask.ALL,dtype=tla.Float32)
        p0,p1,p2 = load_bf16(io),load_bf16(io+64),load_bf16(io+128)
        w0,w1,w2,w3 = load_bf16(io+576),load_bf16(io+640),load_bf16(io+704),load_bf16(io+768)
        for token in tla.range(0,length,1):
            x = load_bf16(io+(token+3)*64)
            z = tla.add(tla.add(tla.add(tla.mul(p0,w0),tla.mul(p1,w1)),tla.mul(p2,w2)),tla.mul(x,w3))
            v = tla.div(z,tla.add(one,tla.exp(tla.sub(zero,z)))).to(tla.BFloat16,DOWN).to(tla.Float32,UP)
            p0,p1,p2 = p1,p2,x
            base_k,base_q = zero,zero
            if tla.const_expr(fp32_state):
                base_k,base_q = load_f32(result+token*128),load_f32(result+token*128+64)
            else:
                base_k = tla.add(load_f32(result+token*256),load_f32(result+token*256+64))
                base_q = tla.add(load_f32(result+token*256+128),load_f32(result+token*256+192))
            for previous in tla.range(0,token,1):
                coefficient = flat(ctx+3072+token*8+previous,64).load(SCALAR_LOAD)
                base_k = tla.add(base_k,tla.mul(load_f32(ctx+previous*64),coefficient))
            raw_beta = flat(io+832+token*16,64).load(SCALAR_BF16).to(tla.Float32,UP)
            b = tla.div(one,tla.add(one,tla.exp(tla.sub(zero,raw_beta))))
            u = tla.mul(b,tla.sub(v,base_k))
            flat(ctx+token*64,64).store(u)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE,tla.params.MemType.VEC_LOAD)
            for q_previous in tla.range(0,token+1,1):
                q_coefficient = flat(ctx+3072+64+token*8+q_previous,64).load(SCALAR_LOAD)
                base_q = tla.add(base_q,tla.mul(load_f32(ctx+q_previous*64),q_coefficient))
            y = base_q.to(tla.BFloat16,DOWN).to(tla.Float32,UP)
            flat(ctx+512+token*64,64).store(y)
            flat(ctx+1408+token*8,1).store(sum64(tla.mul(y,y),mask),SCALAR_STORE)
    tla.pipe_barrier(tla.pipes.ALL)
    record_offset = row.to(tla.Int64)*tla.Int64(49152)+head.to(tla.Int64)*tla.Int64(768)+half.to(tla.Int64)*tla.Int64(64)
    tla.copy(matrix(correction.ptr+record_offset,length,64,128),matrix(ctx,length,64,64),cache_policy=tla.params.CachePolicy.DISABLE)
    reduce_gm = tla.recast_ptr(workspace.ptr+slot_base+16384+local_head*512+half*256,dtype=tla.Float32)
    tla.copy(matrix(reduce_gm,length,1,8),matrix(ctx+1408,length,1,8),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
    if tla.const_expr(coalesce_history):
        # Assemble each complete history window inside the existing IO arena.
        old_raw = tla.recast_ptr(ctx+3328,dtype=tla.BFloat16)
        for field in tla.range_constexpr(2):
            channel = field*8192+head*128+half*64
            tile = io+1024+field*512
            tla.copy(flat(tile,64),flat(old_raw+field*256+half*64,64))
            tla.copy(flat(tile+64,64),flat(old_raw+field*256+128+half*64,64))
            tla.copy(matrix(tile+128,length,64,64),matrix(qkv.ptr+begin.to(tla.Int64)*tla.Int64(24576)+channel,length,64,24576))
        tla.pipe_barrier(tla.pipes.ALL)
        for field in tla.range_constexpr(2):
            channel = field*8192+head*128+half*64
            destination = history.ptr+page.to(tla.Int64)*hp+channel
            tla.copy(matrix(destination,length+2,64,hr),matrix(io+1024+field*512,length+2,64,64),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
        destination_v = history.ptr+page.to(tla.Int64)*hp+vchannel
        tla.copy(matrix(destination_v,length+2,64,hr),matrix(io+64,length+2,64,64),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
        tla.pipe_barrier(tla.pipes.ALL)
    else:
        # All AIVs have completed S0 for this row before the result-ready handshake.
        old_raw = tla.recast_ptr(ctx+3328,dtype=tla.BFloat16)
        for field in tla.range_constexpr(2):
            channel = field*8192+head*128+half*64
            destination = history.ptr+page.to(tla.Int64)*hp+channel
            tla.copy(matrix(destination,2,64,hr),matrix(old_raw+field*256+half*64,2,64,128),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
            tla.copy(matrix(io+1024,length,64,64),matrix(qkv.ptr+begin.to(tla.Int64)*tla.Int64(24576)+channel,length,64,24576))
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(matrix(destination+tla.Int64(2)*hr,length,64,hr),matrix(io+1024,length,64,64),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
            tla.pipe_barrier(tla.pipes.ALL)
        destination_v = history.ptr+page.to(tla.Int64)*hp+vchannel
        tla.copy(matrix(destination_v,2,64,hr),matrix(io+64,2,64,64),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
        tla.copy(matrix(destination_v+tla.Int64(2)*hr,length,64,hr),matrix(io+192,length,64,64),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def stage2_gate(output,workspace,ctx,io,out_buf,begin,length,head,slot_base,local_head,half,eps,reuse_cache:tla.Constexpr):
    rms = tla.recast_ptr(io,dtype=tla.Float32)
    gate = tla.recast_ptr(ctx+1024,dtype=tla.BFloat16)
    reduce_gm = tla.recast_ptr(workspace.ptr+slot_base+16384+local_head*512,dtype=tla.Float32)
    tla.copy(flat(rms,128),flat(reduce_gm,128),cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode='simd'):
        zero,one = tla.full(0.,tla.Float32),tla.full(1.,tla.Float32)
        epsilon = tla.full(eps,tla.Float32)
        mask = tla.create_mask(pattern=tla.mask.ALL,dtype=tla.Float32)
        weight = load_f32(ctx+1280)
        for token in tla.range_constexpr(6):
            if token < length:
                total = tla.add(flat(rms+token*8,64).load(SCALAR_LOAD),flat(rms+64+token*8,64).load(SCALAR_LOAD))
                denominator = tla.sqrt(tla.add(tla.mul(total,tla.full(0.0078125,tla.Float32)),epsilon))
                normalized = tla.mul(tla.div(load_f32(ctx+512+token*64),denominator),weight)
                gated = tla.div(normalized,tla.add(one,tla.exp(tla.sub(zero,load_bf16(gate+token*64)))))
                save_bf16(out_buf+token*64,gated)
    tla.pipe_barrier(tla.pipes.ALL)
    destination = output.ptr+begin.to(tla.Int64)*tla.Int64(8192)+head*128+half*64
    tla.copy(matrix(destination,length,64,8192),matrix(out_buf,length,64,64),cache_policy=tla.params.CachePolicy.DISABLE if reuse_cache else tla.params.CachePolicy.NORMAL)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def consume_work(qkv,beta,g2,taps,history,gamma,correction,starts,pages,accepted,output,workspace,
                  ctx_base,io,results,out_base,n,core,half,hp,hr,page_stride,eps,
                  rms_written,rms_visible,fp32_state:tla.Constexpr,reuse_cache:tla.Constexpr, coalesce_history:tla.Constexpr):
    rows = 16 if fp32_state else 32
    work = core+n*tla.arch.block_num()
    row = work//32
    begin,end = starts[row],starts[row+1]
    length = end-begin
    page = pages[row.to(tla.Int64)*page_stride]
    slot = n%2
    slot_base = (core*2+slot)*17408
    for local_head in tla.range_constexpr(2):
        head = (work%32)*2+local_head
        if page > 0 and length > 0:
            stage2_solve(qkv,beta,g2,taps,history,gamma,correction,workspace,
                         ctx_base+(slot*2+local_head)*4096,io,results+(slot*2+local_head)*rows*64,
                         row,head,page,begin,length,accepted[row],hp,hr,slot_base,local_head,half,fp32_state,reuse_cache,coalesce_history)
    vector_set(rms_written,rms_written,0,half,tla.pipes.MTE3)
    vector_wait(rms_visible,rms_visible,0,half,tla.pipes.MTE2)
    for local_head in tla.range_constexpr(2):
        head = (work%32)*2+local_head
        if page > 0 and length > 0:
            stage2_gate(output,workspace,ctx_base+(slot*2+local_head)*4096,io,out_base+slot*2048,
                        begin,length,head,slot_base,local_head,half,eps,reuse_cache)
        elif page == 0 and length > 0:
            with tla.vec.func(mode='simd'):
                save_bf16(io,tla.full(0.,tla.Float32))
            tla.pipe_barrier(tla.pipes.ALL)
            for token in tla.range(begin,end,1):
                tla.copy(flat(output.ptr+token.to(tla.Int64)*tla.Int64(8192)+head*128+half*64,64),flat(io,64),cache_policy=tla.params.CachePolicy.DISABLE if reuse_cache else tla.params.CachePolicy.NORMAL)
            tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel(core_ratio=tla.arch.C1V2)
def glm_kda_pd_verify(qkv:tla.Tensor, g1:tla.Tensor, beta:tla.Tensor, g2:tla.Tensor,
                      taps:tla.Tensor, history:tla.Tensor, a_log:tla.Tensor, bias:tla.Tensor,
                      gamma:tla.Tensor, checkpoint:tla.Tensor, starts:tla.Tensor,
                      pages:tla.Tensor, accepted:tla.Tensor, correction:tla.Tensor,
                      kg:tla.Tensor, decay_cache:tla.Tensor, normalized_key:tla.Tensor,
                      output:tla.Tensor, workspace:tla.Tensor,
                      batch:tla.Int32, capacity:tla.Int32, hp:tla.Int64, hr:tla.Int64,
                      sp:tla.Int64, sh:tla.Int64, page_stride:tla.Int64,
                      lower:tla.Float32, eps:tla.Float32,
                      fp32_state:tla.Constexpr, stage:tla.Constexpr=2, reuse_cache:tla.Constexpr=True, coalesce_history:tla.Constexpr=True):
    # Final resource arena: context[0,64KiB), IO[64,96KiB), fixed[96,100KiB),
    # result[100,116/132KiB), output[116/132,124/140KiB).
    ub = tla.allocate((124 if fp32_state else 140)*1024,tla.UInt8,tla.AddressSpace.ub,256)
    ctx_base = tla.recast_ptr(ub,dtype=tla.Float32)
    io = tla.recast_ptr(ub+64*1024,dtype=tla.BFloat16)
    probe = tla.recast_ptr(ub+80*1024,dtype=tla.Float32 if fp32_state else tla.BFloat16)
    record = tla.recast_ptr(ub+88*1024,dtype=tla.BFloat16)
    rows = 16 if fp32_state else 32
    results = tla.recast_ptr(ub+100*1024,dtype=tla.Float32)
    out_base = tla.recast_ptr(ub+(116 if fp32_state else 132)*1024,dtype=tla.BFloat16)
    l1_state = tla.allocate(3*2*16384,tla.Float32 if fp32_state else tla.BFloat16,tla.AddressSpace.l1,512)
    l1_probe = tla.allocate(2*2*rows*128,tla.Float32 if fp32_state else tla.BFloat16,tla.AddressSpace.l1,512)
    l0a = tla.allocate(2*rows*64,tla.Float32 if fp32_state else tla.BFloat16,tla.AddressSpace.l0a,512)
    l0b = tla.allocate(2*64*128,tla.Float32 if fp32_state else tla.BFloat16,tla.AddressSpace.l0b,512)
    l0c = tla.allocate(2*2*rows*128,tla.Float32,tla.AddressSpace.l0c,1024)
    probe0,probe1 = tla.cross_flag('probe0',mode=4),tla.cross_flag('probe1',mode=4)
    ready0,ready1 = tla.cross_flag('ready0',mode=4),tla.cross_flag('ready1',mode=4)
    free0,free1 = tla.cross_flag('free0',mode=4),tla.cross_flag('free1',mode=4)
    rms_written = tla.cross_flag('rms_written',mode=4)
    rms_visible = tla.cross_flag('rms_visible',mode=4)
    sr0 = tla.flag('sr0',tla.pipes.MTE2,tla.pipes.MTE1,id=0)
    sr1 = tla.flag('sr1',tla.pipes.MTE2,tla.pipes.MTE1,id=1)
    sr2 = tla.flag('sr2',tla.pipes.MTE2,tla.pipes.MTE1,id=2)
    sf0 = tla.flag('sf0',tla.pipes.MTE1,tla.pipes.MTE2,id=0)
    sf1 = tla.flag('sf1',tla.pipes.MTE1,tla.pipes.MTE2,id=1)
    sf2 = tla.flag('sf2',tla.pipes.MTE1,tla.pipes.MTE2,id=2)
    pr = tla.flag('pr',tla.pipes.MTE2,tla.pipes.MTE1,id=3)
    lo0 = tla.flag('lo0',tla.pipes.CUBE,tla.pipes.MTE1,id=0)
    lo1 = tla.flag('lo1',tla.pipes.CUBE,tla.pipes.MTE1,id=1)
    loaded = tla.flag('loaded',tla.pipes.MTE1,tla.pipes.CUBE,id=0)
    acc = tla.flag('acc',tla.pipes.CUBE,tla.pipes.FIX,id=0)
    with tla.cube():
        if tla.const_expr(stage >= 1):
            core = tla.arch.block_idx()
            count = (batch*32+tla.arch.block_num()-1-core)//tla.arch.block_num()
            two = count
            if two > 2:
                two = 2
            three = count
            if three > 3:
                three = 3
            tla.set_flag(lo0)
            tla.set_flag(lo1)
            for warm in tla.range(0,two,1):
                prefetch_state(checkpoint,starts,pages,l1_state,core+warm*tla.arch.block_num(),warm,sp,sh,page_stride,reuse_cache)
                set_three(sr0,sr1,sr2,warm%3)
            for n in tla.range(0,count,1):
                slot = n%2
                work = core+n*tla.arch.block_num()
                row = work//32
                page = pages[row.to(tla.Int64)*page_stride]
                if n >= 2:
                    cube_wait(free0,free1,slot,tla.pipes.MTE2)
                cube_wait(probe0,probe1,slot,tla.pipes.MTE2)
                wait_three(sr0,sr1,sr2,n%3)
                for local_head in tla.range_constexpr(2):
                    c = tla.make_tensor_like(l0c+(slot*2+local_head)*rows*128,
                                             matrix(results,rows,128,128),tla.arch.L0Clayout)
                    if page > 0 and starts[row+1] > starts[row]:
                        probe_gm = tla.recast_ptr(workspace.ptr+(core*2+slot)*17408+local_head*8192,dtype=tla.Float32 if fp32_state else tla.BFloat16)
                        source_a = matrix(probe_gm,rows,128,128)
                        a = tla.make_tensor_like(l1_probe+(slot*2+local_head)*rows*128,source_a,tla.arch.zN)
                        b = tla.make_tensor_like(l1_state+((n%3)*2+local_head)*16384,
                                                 matrix(checkpoint.ptr,128,128,128),tla.arch.nZ)
                        tla.copy(a,source_a,cache_policy=tla.params.CachePolicy.NORMAL if reuse_cache else tla.params.CachePolicy.DISABLE)
                        tla.set_flag(pr)
                        tla.wait_flag(pr)
                        for k in tla.range_constexpr(2):
                            if tla.const_expr(k == 0):
                                tla.wait_flag(lo0)
                            else:
                                tla.wait_flag(lo1)
                            ap = tla.tile_view(a,tla.make_shape(rows,64),tla.make_coord(0,k))
                            bp = tla.tile_view(b,tla.make_shape(64,128),tla.make_coord(k,0))
                            aa = tla.make_tensor_like(l0a+k*rows*64,ap,tla.arch.zN)
                            bb = tla.make_tensor_like(l0b+k*64*128,bp,tla.arch.nZ)
                            tla.copy(aa,ap)
                            tla.copy(bb,bp)
                            tla.set_flag(loaded)
                            tla.wait_flag(loaded)
                            tla.mmad(c,aa,bb,init_c=(k == 0))
                            if tla.const_expr(k == 0):
                                tla.set_flag(lo0)
                            else:
                                tla.set_flag(lo1)
                    # Prefetch the third state slot while the first head computes.
                    if tla.const_expr(local_head == 0):
                        future = n+2
                        if future < count:
                            if future >= 3:
                                wait_three(sf0,sf1,sf2,future%3)
                            prefetch_state(checkpoint,starts,pages,l1_state,core+future*tla.arch.block_num(),future,sp,sh,page_stride,reuse_cache)
                            set_three(sr0,sr1,sr2,future%3)
                    if page > 0 and starts[row+1] > starts[row]:
                        tla.set_flag(acc)
                        tla.wait_flag(acc)
                        target = matrix(results+(slot*2+local_head)*rows*64,rows,128,64)
                        tla.copy(target,c,tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_N))
                set_three(sf0,sf1,sf2,n%3)
                cube_set(ready0,ready1,slot,tla.pipes.FIX)
                if tla.const_expr(stage >= 2):
                    if n >= 1:
                        cube_wait(rms_written,rms_written,0,tla.pipes.MTE2)
                        cube_set(rms_visible,rms_visible,0,tla.pipes.MTE2)
            if tla.const_expr(stage >= 2):
                cube_wait(rms_written,rms_written,0,tla.pipes.MTE2)
                cube_set(rms_visible,rms_visible,0,tla.pipes.MTE2)
            for last in tla.range(0,two,1):
                cube_wait(free0,free1,(count-1-last)%2,tla.pipes.MTE2)
            for state_last in tla.range(0,three,1):
                wait_three(sf0,sf1,sf2,(count-1-state_last)%3)
            tla.wait_flag(lo0)
            tla.wait_flag(lo1)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        core = tla.arch.block_idx()
        half = tla.arch.sub_block_idx()
        count = (batch*32+tla.arch.block_num()-1-core)//tla.arch.block_num()
        for n in tla.range(0,count,1):
            work = core+n*tla.arch.block_num()
            row = work//32
            begin,end = starts[row],starts[row+1]
            length = end-begin
            page = pages[row.to(tla.Int64)*page_stride]
            slot = n%2
            for local_head in tla.range_constexpr(2):
                head = (work%32)*2+local_head
                if page > 0 and length > 0:
                    stage0(qkv,g1,taps,history,a_log,bias,kg,decay_cache,normalized_key,
                           workspace,ctx_base+(slot*2+local_head)*4096,io,probe,record,
                           row,head,page,begin,length,accepted[row],hp,hr,
                           (core*2+slot)*17408,local_head,half,lower,fp32_state)
                    if tla.const_expr(stage == 0):
                        if half == 0:
                            observed = tla.recast_ptr(output.ptr,dtype=tla.Float32)
                            tla.copy(flat(observed+row.to(tla.Int64)*tla.Int64(8192)+head*128,128),
                                     flat(ctx_base+(slot*2+local_head)*4096+3072,128))
            if tla.const_expr(stage >= 1):
                vector_set(probe0,probe1,slot,half,tla.pipes.MTE3)
                if n >= 1:
                    vector_wait(ready0,ready1,(n-1)%2,half,tla.pipes.VECTOR)
                    tla.pipe_barrier(tla.pipes.ALL)
                    if tla.const_expr(stage == 1):
                        observe_result(output,results,starts,pages,n-1,core,half,page_stride,rows)
                    else:
                        consume_work(qkv,beta,g2,taps,history,gamma,correction,starts,pages,accepted,output,workspace,
                                     ctx_base,io,results,out_base,n-1,core,half,hp,hr,page_stride,eps,
                                     rms_written,rms_visible,fp32_state,reuse_cache,coalesce_history)
                    vector_set(free0,free1,(n-1)%2,half,tla.pipes.MTE3)
        if tla.const_expr(stage >= 1):
            vector_wait(ready0,ready1,(count-1)%2,half,tla.pipes.VECTOR)
            tla.pipe_barrier(tla.pipes.ALL)
            if tla.const_expr(stage == 1):
                observe_result(output,results,starts,pages,count-1,core,half,page_stride,rows)
            else:
                consume_work(qkv,beta,g2,taps,history,gamma,correction,starts,pages,accepted,output,workspace,
                             ctx_base,io,results,out_base,count-1,core,half,hp,hr,page_stride,eps,
                             rms_written,rms_visible,fp32_state,reuse_cache,coalesce_history)
            vector_set(free0,free1,(count-1)%2,half,tla.pipes.MTE3)
        if tla.const_expr(stage >= 2):
            tail = starts[batch]
            with tla.vec.func(mode='simd'):
                save_bf16(io,tla.full(0.,tla.Float32))
            tla.pipe_barrier(tla.pipes.ALL)
            for chunk in tla.range(core*2+half,(capacity-tail)*128,tla.arch.block_num()*2):
                tla.copy(flat(output.ptr+tail.to(tla.Int64)*tla.Int64(8192)+chunk.to(tla.Int64)*tla.Int64(64),64),flat(io,64),cache_policy=tla.params.CachePolicy.DISABLE if reuse_cache else tla.params.CachePolicy.NORMAL)
        tla.pipe_barrier(tla.pipes.ALL)
