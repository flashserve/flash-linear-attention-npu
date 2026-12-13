"""CATLASS Python DSL device kernels for the Ascend 950 GLM KDA layer."""

import catlass.tla as tla


@tla.jit
def copy_weight_tile(dst: tla.Tensor, src: tla.Tensor, column_tile, streaming_input):
    # Short or partial input panels use the column-level cache policy.
    if streaming_input and column_tile % 8 != 0:
        tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        tla.copy(dst, src)


@tla.jit
def load_weight_panel(dst: tla.Tensor, src: tla.Tensor, column_tile, streaming_input, full_panel, k_panel):
    """Transfer a full input panel in four K stripes before its original MTE1 fence."""
    if streaming_input and full_panel:
        for stripe in tla.range(0, 4, 1):
            block = tla.tile_view(src, tla.make_shape(256, 64), tla.make_coord(stripe, 0))
            target = tla.tile_view(dst, tla.make_shape(256, 64), tla.make_coord(stripe, 0))
            if (column_tile * 5 + column_tile // 16 + k_panel * 3 + stripe) % 16 < 1:
                tla.copy(target, block)
            else:
                tla.copy(target, block, cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        copy_weight_tile(dst, src, column_tile, streaming_input)


_Q_WIDEN = tla.params.CastParams()
_Q_UNPACK = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)


@tla.jit
def early_vector_q(x: tla.Tensor, wi: tla.Tensor, merged: tla.Tensor, ub_rows: tla.Tensor):
    """Project the first 64 Q channels while Cube handles the remaining input columns."""
    tokens, hidden = x.origin_shape
    max_hidden = 4096
    x_ub = ub_rows.ptr
    w_ub = tla.allocate(max_hidden, tla.BFloat16, tla.AddressSpace.ub, 256)
    sums_ub = tla.allocate(8 * 64, tla.Float32, tla.AddressSpace.ub, 256)
    row_layout = tla.make_layout(tla.make_shape(1, hidden), tla.make_stride(hidden, 1), layoutTag=tla.arch.RowMajor)
    for token in tla.range(0, tokens, 1):
        input_row = tla.make_tensor(x.ptr + token * hidden, row_layout)
        cached_row = tla.make_tensor(x_ub + token * max_hidden, row_layout)
        tla.copy(cached_row, input_row)
    inputs = tla.make_tensor(x_ub, tla.make_layout(tla.make_shape(8 * max_hidden), tla.make_stride(1)))
    weights = tla.make_tensor(w_ub, tla.make_layout(tla.make_shape(max_hidden), tla.make_stride(1)))
    sums = tla.make_tensor(sums_ub, tla.make_layout(tla.make_shape(8 * 64), tla.make_stride(1)))
    core = tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx()
    for col in tla.range(core, 64, 2 * tla.arch.block_num()):
        source = tla.make_tensor(wi.ptr + col.to(tla.Int64) * hidden.to(tla.Int64), row_layout)
        cached = tla.make_tensor(w_ub, row_layout)
        tla.copy(cached, source)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            for group in tla.range(0, (tokens + 1) // 2, 1):
                token0 = group * 2
                token1 = token0 + 1
                if token1 >= tokens:
                    token1 = token0
                sum0 = tla.full(0.0, tla.Float32)
                sum1 = tla.full(0.0, tla.Float32)
                for part in tla.range(0, hidden // 64, 1):
                    w = tla.tile_view(weights, tla.make_shape(64), tla.make_coord(part)).load(_Q_UNPACK).to(tla.Float32, _Q_WIDEN)
                    v0 = tla.tile_view(inputs, tla.make_shape(64), tla.make_coord(token0 * 64 + part)).load(_Q_UNPACK).to(tla.Float32, _Q_WIDEN)
                    sum0 = tla.add(sum0, tla.mul(w, v0))
                    v1 = tla.tile_view(inputs, tla.make_shape(64), tla.make_coord(token1 * 64 + part)).load(_Q_UNPACK).to(tla.Float32, _Q_WIDEN)
                    sum1 = tla.add(sum1, tla.mul(w, v1))
                value0 = sum0.reduce(tla.ReductionOp.ADD, mask=mask)
                tla.tile_view(sums, tla.make_shape(64), tla.make_coord(token0)).store(tla.full(value0, dtype=tla.Float32))
                value1 = sum1.reduce(tla.ReductionOp.ADD, mask=mask)
                tla.tile_view(sums, tla.make_shape(64), tla.make_coord(group * 2 + 1)).store(tla.full(value1, dtype=tla.Float32))
        tla.pipe_barrier(tla.pipes.ALL)
        target = tla.make_tensor(merged.ptr + col, tla.make_layout(tla.make_shape(tokens, 1), tla.make_stride(merged.origin_shape[1], 1)))
        with tla.vec.func(mode="simt", thread_block_dim=32):
            lane, _, _ = tla.arch.thread_idx()
            if lane < tokens:
                target[lane, 0] = sums[lane * 64].to(tla.BFloat16)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def expand_output_gate(ga: tla.Tensor, wg: tla.Tensor, gate: tla.Tensor,
                       weights: tla.Tensor, input_stride, first_head, head_count):
    """Expand one head's 128-dimensional gate factors on its owning Vector core."""
    core = tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx()
    token_count = ga.origin_shape[0]
    if core < head_count:
        head = first_head + core
        info = tla.allocate(1024, tla.Float32, tla.AddressSpace.ub, 256)
        activations = tla.make_tensor(info, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
        layout = tla.make_layout(tla.make_shape(1, 16384), tla.make_stride(16384, 1), layoutTag=tla.arch.RowMajor)
        source = tla.make_tensor(ga.ptr, tla.make_layout(tla.make_shape(8, 128), tla.make_stride(input_stride, 1)))
        result = tla.make_tensor(gate.ptr + head.to(tla.Int64) * tla.Int64(128), tla.make_layout(tla.make_shape(8, 128), tla.make_stride(gate.origin_shape[1], 1)))
        weights_gm = tla.make_tensor(wg.ptr + head.to(tla.Int64) * tla.Int64(16384), layout)
        weights_ub = tla.make_tensor(weights.ptr, layout)
        tla.copy(weights_ub, weights_gm)
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            tid, _, _ = tla.arch.thread_idx()
            if tid < token_count * 128:
                activations[tid] = source[tid // 128, tid % 128].to(tla.Float32)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane_id, _, _ = tla.arch.thread_idx()
            channel = lane_id // 8
            lane = lane_id % 8
            for group_t in tla.range(0, (token_count + 1) // 2, 1):
                t0 = group_t * 2
                sum0 = tla.Float32(0.0)
                t1 = group_t * 2 + 1
                if t1 >= token_count:
                    t1 = group_t * 2
                sum1 = tla.Float32(0.0)
                for k8 in tla.range(0, 16, 1):
                    k = k8 * 8 + lane
                    weight = weights[channel * 128 + k].to(tla.Float32)
                    sum0 = sum0 + weight * activations[t0 * 128 + k]
                    sum1 = sum1 + weight * activations[t1 * 128 + k]
                sum0 = sum0 + tla.arch.shuffle_sync_down(sum0, 4, 8)
                sum0 = sum0 + tla.arch.shuffle_sync_down(sum0, 2, 8)
                sum0 = sum0 + tla.arch.shuffle_sync_down(sum0, 1, 8)
                if lane == 0:
                    result[t0, channel] = sum0.to(tla.BFloat16)
                sum1 = sum1 + tla.arch.shuffle_sync_down(sum1, 4, 8)
                sum1 = sum1 + tla.arch.shuffle_sync_down(sum1, 2, 8)
                sum1 = sum1 + tla.arch.shuffle_sync_down(sum1, 1, 8)
                if lane == 0 and t0 + 1 < token_count:
                    result[t1, channel] = sum1.to(tla.BFloat16)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def load_group_weight(dst, src, keep, prefix_event=None, release_half: tla.Constexpr=False):
    for stripe in tla.range(0, 4, 1):
        origin = tla.make_coord(stripe, 0)
        block = tla.tile_view(src, tla.make_shape(256, 64), origin)
        target = tla.tile_view(dst, tla.make_shape(256, 64), origin)
        if keep:
            tla.copy(target, block)
        else:
            tla.copy(target, block, cache_policy=tla.params.CachePolicy.DISABLE)
        if tla.const_expr(release_half):
            if stripe == 1:
                tla.set_flag(prefix_event)


@tla.jit
def copy_output_weight(dst, src, column, column_count, selective: tla.Constexpr, rotate_slabs: tla.Constexpr=False, k_panel=0):
    if tla.const_expr(selective):
        keep = 2 * column < column_count
        if src.origin_shape[0] == 1024 and src.origin_shape[1] == 64:
            if tla.const_expr(rotate_slabs):
                keep=(k_panel+column//4)%4<2
            load_group_weight(dst,src,keep)
        elif keep:
            tla.copy(dst, src)
        else:
            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        tla.copy(dst, src)


@tla.jit
def project(x: tla.Tensor, weight_t: tla.Tensor, out: tla.Tensor, first_col, n, component_pitch, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, stream_tiles: tla.Constexpr, warm_weight: tla.Constexpr, lead_qkv: tla.Constexpr, output_phase: tla.Constexpr, cut, input_weight: tla.Constexpr=False, offload_q=False, short_weights: tla.Constexpr=False,
            release_half: tla.Constexpr=False, prefix_event=None, publish_early: tla.Constexpr=False, cube_group=None, c2v=None, v2c=None, ready_round=0, reuse_input:tla.Constexpr=False, batch_weight_reuse=False):
    """BF16 linear, FP32 accumulation. Output phases 1 and 2 keep the K prefix
    in L0C and resume from cut; phase 0 computes the full K reduction.
    """
    m, k = x.origin_shape
    streaming_input = False
    if tla.const_expr(input_weight):
        weight_elements = k.to(tla.Int64) * weight_t.origin_shape[1].to(tla.Int64)
        threshold = tla.Int64(67108864)
        streaming_input = m <= 16 and weight_elements > threshold
    cols = (n + 63) // 64
    row_tiles = cols
    if component_pitch > 0:
        row_tiles = 3 * cols
    skipped = tla.Int32(0)
    if tla.const_expr(lead_qkv):
        if offload_q:
            skipped = tla.Int32(1)
        aux_start = 3 * component_pitch
        aux_panels = (out.origin_shape[1] - aux_start + 63) // 64
        row_tiles = aux_panels + 3 * cols - skipped
    if tla.const_expr(stream_tiles):
        tla.set_flag(l1_even)
        tla.set_flag(l1_odd)
        tla.set_flag(l0_even)
        tla.set_flag(l0_odd)
        tla.set_flag(acc_free)
    panel_begin = tla.Int32(0)
    panel_end = (k + 1023) // 1024
    if tla.const_expr(output_phase == 1):
        panel_end = cut
    if tla.const_expr(output_phase == 2):
        panel_begin = cut
    # Column tiles share the activation rows. Up to four panels fit the reserved L1 area.
    pin_activation = False
    if tla.const_expr(output_phase > 0 or (short_weights and input_weight)):
        pin_activation = m <= 16 and panel_end - panel_begin <= 4
        if pin_activation and not reuse_input and not release_half:
            for slab in tla.range(panel_begin, panel_end, 1):
                source_a = tla.tile_view(x, tla.make_shape(16, 1024), tla.make_coord(0, slab))
                held_a = tla.make_tensor_like(a1 + (slab - panel_begin) * (16 * 1024), source_a)
                tla.copy(held_a, source_a)
            tla.set_flag(l1_ready)
            tla.wait_flag(l1_ready)
    for tile in tla.range(tla.arch.block_idx(), ((m + 15) // 16) * row_tiles, tla.arch.block_num()):
        r = tile // row_tiles
        panel = tile % row_tiles
        # Group equal weight columns across independent token-row tiles.
        if tla.const_expr(output_phase == 0 and (input_weight or warm_weight)):
            if batch_weight_reuse:
                token_tiles = (m + 15) // 16
                r = tile % token_tiles
                panel = tile // token_tiles
        c = first_col // 64 + panel % cols + (panel // cols) * (component_pitch // 64)
        if tla.const_expr(lead_qkv):
            if panel < aux_panels:
                c = aux_start // 64 + panel
            else:
                off = panel - aux_panels + skipped
                c = off % cols + (off // cols) * (component_pitch // 64)
        keep_weight = False
        if tla.const_expr(short_weights and input_weight):
            # Issue four panels per component so cached and HBM reads can overlap.
            if component_pitch > 0 and cols % 4 == 0:
                task = panel
                eligible = True
                if tla.const_expr(lead_qkv):
                    task = panel - aux_panels + skipped
                    eligible = panel >= aux_panels
                if eligible:
                    c = first_col // 64 + (task // 12) * 4 + task % 4 + ((task // 4) % 3) * (component_pitch // 64)
            keep_weight = 4 * c < (weight_t.origin_shape[1] + 63) // 64
        dst = tla.tile_view(out, tla.make_shape(16, 64), tla.make_coord(r, c))
        if tla.const_expr(output_phase > 0):
            acc = tla.make_tensor_like(c0 + (tile // tla.arch.block_num()) * 1024, dst)
        else:
            acc = tla.make_tensor_like(c0, dst)
        if tla.const_expr(not stream_tiles):
            tla.set_flag(l1_even)
            tla.set_flag(l1_odd)
            tla.set_flag(l0_even)
            tla.set_flag(l0_odd)
        for j in tla.range(panel_begin, panel_end, 1):
            a = tla.tile_view(x, tla.make_shape(16, 1024), tla.make_coord(r, j))
            b = tla.tile_view(weight_t, tla.make_shape(1024, 64), tla.make_coord(j, c))
            slot = j % 2
            if slot == 0:
                tla.wait_flag(l1_even)
            else:
                tla.wait_flag(l1_odd)
            a_slot = slot
            if pin_activation:
                a_slot = j - panel_begin
            la = tla.make_tensor_like(a1 + a_slot * (16 * 1024), a)
            w_slot = slot
            if tla.const_expr(warm_weight and output_phase == 2):
                if tile == tla.arch.block_idx() and j == panel_begin + 2:
                    w_slot = tla.Int32(2)
            lb = tla.make_tensor_like(b1 + w_slot * (1024 * 64), b)
            # The first column fills every resident activation slab. The next group of
            # input heads reads those same L1 addresses before the output projection starts.
            load_activation = not pin_activation
            if tla.const_expr(release_half and not reuse_input and (input_weight or output_phase > 0)):
                load_activation = load_activation or tile == tla.arch.block_idx()
            if load_activation:
                tla.copy(la, a)
            partial_ready = False
            if tla.const_expr(release_half and (input_weight or output_phase == 1) and not warm_weight):
                partial_ready = (j + 1) * 1024 <= k and (c + 1) * 64 <= weight_t.origin_shape[1]
            if partial_ready:
                # Alternate hot and streamed K slabs across neighboring column groups.
                cache_band = (j + c // 4) % 4
                allow_cache = cache_band == 0
                if tla.const_expr(output_phase == 1):
                    allow_cache = cache_band < 2
                load_group_weight(lb, b, allow_cache, prefix_event, True)
            elif tla.const_expr(warm_weight):
                warmed = 2
                if tla.const_expr(output_phase == 2):
                    warmed = 3
                if tile != tla.arch.block_idx() or j >= panel_begin + warmed:
                    if tla.const_expr(short_weights and input_weight):
                        if (j + 1) * 1024 <= k and (c + 1) * 64 <= weight_t.origin_shape[1]:
                            load_group_weight(lb, b, keep_weight)
                        else:
                            copy_weight_tile(lb, b, c, streaming_input)
                    elif tla.const_expr(short_weights and output_phase > 0):
                        copy_output_weight(lb, b, c, (weight_t.origin_shape[1] + 63) // 64, True, release_half, j)
                    else:
                        load_weight_panel(lb, b, c, streaming_input, (j + 1) * 1024 <= k and (c + 1) * 64 <= weight_t.origin_shape[1], j)
            else:
                if tla.const_expr(short_weights and input_weight):
                    if (j + 1) * 1024 <= k and (c + 1) * 64 <= weight_t.origin_shape[1]:
                        load_group_weight(lb, b, keep_weight)
                    else:
                        copy_weight_tile(lb, b, c, streaming_input)
                elif tla.const_expr(short_weights and output_phase > 0):
                    copy_output_weight(lb, b, c, (weight_t.origin_shape[1] + 63) // 64, True, release_half, j)
                else:
                    load_weight_panel(lb, b, c, streaming_input, (j + 1) * 1024 <= k and (c + 1) * 64 <= weight_t.origin_shape[1], j)
            tla.set_flag(l1_ready)
            if partial_ready:
                tla.wait_flag(prefix_event)
            else:
                tla.wait_flag(l1_ready)
            remaining = k - j * 1024
            if remaining > 1024:
                remaining = tla.Int32(1024)
            for sub in tla.range(0, (remaining + 255) // 256, 1):
                if partial_ready and sub == 2:
                    tla.wait_flag(l1_ready)
                ap = tla.tile_view(la, tla.make_shape(16, 256), tla.make_coord(0, sub))
                bp = tla.tile_view(lb, tla.make_shape(256, 64), tla.make_coord(sub, 0))
                depth = sub % 2
                if depth == 0:
                    tla.wait_flag(l0_even)
                else:
                    tla.wait_flag(l0_odd)
                ma = tla.make_tensor_like(a0 + depth * (16 * 256), ap)
                mb = tla.make_tensor_like(b0 + depth * (256 * 64), bp)
                tla.copy(ma, ap)
                tla.copy(mb, bp)
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                if tla.const_expr(stream_tiles):
                    if j == panel_begin and sub == 0:
                        tla.wait_flag(acc_free)
                tla.mmad(acc, ma, mb, init_c=(j == 0 and sub == 0))
                if depth == 0:
                    tla.set_flag(l0_even)
                else:
                    tla.set_flag(l0_odd)
            if slot == 0:
                tla.set_flag(l1_even)
            else:
                tla.set_flag(l1_odd)
        if tla.const_expr(not stream_tiles):
            tla.wait_flag(l1_even)
            tla.wait_flag(l1_odd)
            tla.wait_flag(l0_even)
            tla.wait_flag(l0_odd)
        tla.set_flag(acc_ready)
        tla.wait_flag(acc_ready)
        if tla.const_expr(output_phase != 1):
            tla.copy(dst, acc)
        if tla.const_expr(stream_tiles):
            tla.set_flag(acc_free)
        else:
            tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(publish_early):
            if tile == tla.arch.block_idx() + (ready_round - 1) * tla.arch.block_num():
                barrier_c(cube_group, c2v, v2c)
    if tla.const_expr(stream_tiles):
        tla.wait_flag(l1_even)
        tla.wait_flag(l1_odd)
        tla.wait_flag(l0_even)
        tla.wait_flag(l0_odd)
        tla.wait_flag(acc_free)


@tla.jit
def vector_at(buf: tla.Tensor, offset):
    return tla.make_tensor(buf.ptr + offset, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))


@tla.jit
def matrix_at(buf: tla.Tensor, offset):
    return tla.make_tensor(buf.ptr + offset, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))


@tla.jit
def split_low_rank(merged: tla.Tensor, fa: tla.Tensor, ga: tla.Tensor, heads: int):
    for t in tla.range(tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx(), merged.origin_shape[0], tla.arch.block_num() * 2):
        start = t.to(tla.Int64) * merged.origin_shape[1].to(tla.Int64) + (heads * 385).to(tla.Int64)
        src_f = vector_at(merged, start)
        src_g = vector_at(merged, start + tla.Int64(128))
        dst_f = vector_at(fa, t.to(tla.Int64) * tla.Int64(128))
        dst_g = vector_at(ga, t.to(tla.Int64) * tla.Int64(128))
        with tla.vec.func(mode="simt", thread_block_dim=128):
            lane, _, _ = tla.arch.thread_idx()
            dst_f[lane] = src_f[lane]
            dst_g[lane] = src_g[lane]
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def convolve(merged: tla.Tensor, coeff: tla.Tensor, conv: tla.Tensor,
             filtered: tla.Tensor, starts: tla.Tensor, pages: tla.Tensor,
             counts: tla.Tensor, records: tla.Tensor, pending: tla.Tensor,
             page_stride: tla.Int64, channel_stride: tla.Int64, time_stride: tla.Int64,
             index_stride: int, batch: int, heads: int, deferred: int, mapped: int, first_head, active_heads):
    width = (heads * 384).to(tla.Int64)
    for chain in tla.range(tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx(), batch * active_heads, tla.arch.block_num() * 2):
        b = chain // active_heads
        head = first_head + chain % active_heads
        for component in tla.range(0, 3, 1):
            feature = ((component * heads + head) * 128).to(tla.Int64)
            page = pages[b * index_stride]
            begin = starts[b]
            end = starts[b + 1]
            if page > 0 and end > begin:
                offset = tla.Int32(0)
                if deferred != 0:
                    record = records[b]
                    if record >= 0:
                        previous = pending[record]
                        if previous > 0:
                            offset = previous - 1
                else:
                    accepted = counts[b]
                    if accepted > 0:
                        offset = accepted - 1
                base = page.to(tla.Int64) * page_stride + feature * channel_stride
                weights = tla.make_tensor(coeff.ptr + feature * tla.Int64(4),
                    tla.make_layout(tla.make_shape(512), tla.make_stride(1)))
                channel_layout = tla.make_layout(tla.make_shape(128), tla.make_stride(channel_stride))
                first = base + offset.to(tla.Int64) * time_stride
                h0 = tla.make_tensor(conv.ptr + first, channel_layout)
                h1 = tla.make_tensor(conv.ptr + first + time_stride, channel_layout)
                h2 = tla.make_tensor(conv.ptr + first + time_stride + time_stride, channel_layout)
                d0 = tla.make_tensor(conv.ptr + base, channel_layout)
                d1 = tla.make_tensor(conv.ptr + base + time_stride, channel_layout)
                length = end - begin
                shape = tla.make_shape(length, 128)
                source = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * merged.origin_shape[1].to(tla.Int64) + feature,
                    tla.make_layout(shape, tla.make_stride(merged.origin_shape[1], 1)))
                output = tla.make_tensor(filtered.ptr + begin.to(tla.Int64) * width + feature,
                    tla.make_layout(shape, tla.make_stride(width, 1)))
                window = tla.make_tensor(conv.ptr + base + time_stride + time_stride,
                    tla.make_layout(shape, tla.make_stride(time_stride, channel_stride)))
                with tla.vec.func(mode="simt", thread_block_dim=128):
                    lane, _, _ = tla.arch.thread_idx()
                    prev0 = h0[lane]
                    prev1 = h1[lane]
                    prev2 = h2[lane]
                    d0[lane] = prev1
                    d1[lane] = prev2
                    c0 = weights[lane * 4]
                    c1 = weights[lane * 4 + 1]
                    c2 = weights[lane * 4 + 2]
                    c3 = weights[lane * 4 + 3]
                    for t in tla.range(0, length, 1):
                        x = source[t, lane]
                        z = (prev0.to(tla.Float32) * c0 + prev1.to(tla.Float32) * c1 +
                             prev2.to(tla.Float32) * c2 + x.to(tla.Float32) * c3)
                        output[t, lane] = (z / (1.0 + tla.exp(-z))).to(tla.BFloat16)
                        window[t, lane] = x
                        prev0 = prev1
                        prev1 = prev2
                        prev2 = x
                tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def head_token_rows(buf: tla.Tensor, plane: tla.Constexpr):
    """Eight BF16 token rows for a 128-channel head owned by this Vector core."""
    return tla.make_tensor(buf.ptr + plane * 1024,
        tla.make_layout(tla.make_shape(8, 128), tla.make_stride(128, 1)))


@tla.jit
def convolve_qkv(merged: tla.Tensor, coeff: tla.Tensor, conv: tla.Tensor,
             filtered: tla.Tensor, starts: tla.Tensor, pages: tla.Tensor,
             counts: tla.Tensor, records: tla.Tensor, pending: tla.Tensor,
             page_stride: tla.Int64, channel_stride: tla.Int64, time_stride: tla.Int64,
             index_stride: int, batch: int, heads: int, deferred: int, mapped: int, first_head, active_heads, local_head: tla.Constexpr=False, packet=None):
    width = (heads * 384).to(tla.Int64)
    for chain in tla.range(tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx(), batch * active_heads, tla.arch.block_num() * 2):
        b = chain // active_heads
        head = first_head + chain % active_heads
        feature = (head * 128).to(tla.Int64)
        page = pages[b * index_stride]
        begin = starts[b]
        end = starts[b + 1]
        if page > 0 and end > begin:
            offset = tla.Int32(0)
            if deferred != 0:
                record = records[b]
                if record >= 0:
                    previous = pending[record]
                    if previous > 0:
                        offset = previous - 1
            else:
                accepted = counts[b]
                if accepted > 0:
                    offset = accepted - 1
            base = page.to(tla.Int64) * page_stride + feature * channel_stride
            weights = tla.make_tensor(coeff.ptr + feature * tla.Int64(4),
                tla.make_layout(tla.make_shape(3, 512), tla.make_stride(heads * 512, 1)))
            channel_layout = tla.make_layout(tla.make_shape(3, 128), tla.make_stride((heads * 128).to(tla.Int64) * channel_stride, channel_stride))
            first = base + offset.to(tla.Int64) * time_stride
            h0 = tla.make_tensor(conv.ptr + first, channel_layout)
            h1 = tla.make_tensor(conv.ptr + first + time_stride, channel_layout)
            h2 = tla.make_tensor(conv.ptr + first + time_stride + time_stride, channel_layout)
            d0 = tla.make_tensor(conv.ptr + base, channel_layout)
            d1 = tla.make_tensor(conv.ptr + base + time_stride, channel_layout)
            length = end - begin
            shape = tla.make_shape(length, 128)
            source_q = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * merged.origin_shape[1].to(tla.Int64) + feature,
                tla.make_layout(shape, tla.make_stride(merged.origin_shape[1], 1)))
            window_q = tla.make_tensor(conv.ptr + base + time_stride + time_stride,
                tla.make_layout(shape, tla.make_stride(time_stride, channel_stride)))
            source_k = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * merged.origin_shape[1].to(tla.Int64) + feature + (heads * 128).to(tla.Int64),
                tla.make_layout(shape, tla.make_stride(merged.origin_shape[1], 1)))
            window_k = tla.make_tensor(conv.ptr + base + time_stride + time_stride + (heads * 128).to(tla.Int64) * channel_stride,
                tla.make_layout(shape, tla.make_stride(time_stride, channel_stride)))
            source_v = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * merged.origin_shape[1].to(tla.Int64) + feature + (heads * 256).to(tla.Int64),
                tla.make_layout(shape, tla.make_stride(merged.origin_shape[1], 1)))
            if tla.const_expr(local_head):
                output_q = head_token_rows(packet, 0)
                output_k = head_token_rows(packet, 1)
                output_v = head_token_rows(packet, 2)
            else:
                output_q = tla.make_tensor(filtered.ptr + begin.to(tla.Int64) * width + feature,
                    tla.make_layout(shape, tla.make_stride(width, 1)))
                output_k = tla.make_tensor(filtered.ptr + begin.to(tla.Int64) * width + feature + (heads * 128).to(tla.Int64),
                    tla.make_layout(shape, tla.make_stride(width, 1)))
                output_v = tla.make_tensor(filtered.ptr + begin.to(tla.Int64) * width + feature + (heads * 256).to(tla.Int64),
                    tla.make_layout(shape, tla.make_stride(width, 1)))
            window_v = tla.make_tensor(conv.ptr + base + time_stride + time_stride + (heads * 256).to(tla.Int64) * channel_stride,
                tla.make_layout(shape, tla.make_stride(time_stride, channel_stride)))
            with tla.vec.func(mode="simt", thread_block_dim=512):
                worker, _, _ = tla.arch.thread_idx()
                if worker < 384:
                    component = worker // 128
                    lane = worker % 128
                    prev0 = h0[component, lane]
                    prev1 = h1[component, lane]
                    prev2 = h2[component, lane]
                    d0[component, lane] = prev1
                    d1[component, lane] = prev2
                    c0 = weights[component, lane * 4]
                    c1 = weights[component, lane * 4 + 1]
                    c2 = weights[component, lane * 4 + 2]
                    c3 = weights[component, lane * 4 + 3]
                    for t in tla.range(0, length, 1):
                        x = tla.BFloat16(0.0)
                        if component == 0:
                            x = source_q[t, lane]
                        elif component == 1:
                            x = source_k[t, lane]
                        else:
                            x = source_v[t, lane]
                        z = (prev0.to(tla.Float32) * c0 + prev1.to(tla.Float32) * c1 +
                             prev2.to(tla.Float32) * c2 + x.to(tla.Float32) * c3)
                        result = (z / (1.0 + tla.exp(-z))).to(tla.BFloat16)
                        if component == 0:
                            output_q[t, lane] = result
                            window_q[t, lane] = x
                        elif component == 1:
                            output_k[t, lane] = result
                            window_k[t, lane] = x
                        else:
                            output_v[t, lane] = result
                            window_v[t, lane] = x
                        prev0 = prev1
                        prev1 = prev2
                        prev2 = x
            tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def prepare_verify_tokens(
    queries,
    keys_in,
    decay_logits,
    gate_logits,
    beta_logits,
    dt_vec,
    staged,
    previous_keys,
    sums,
    length,
    a,
    lower,
    cache_mode,
):
    """Prepare K, Q, decay and gate factors for up to eight independent tokens."""
    with tla.vec.func(mode="simt", thread_block_dim=1024):
        worker, _, _ = tla.arch.thread_idx()
        token = worker // 128
        channel = worker % 128
        if worker < 128:
            previous_keys[worker] = tla.Float32(0.0)
        if token < length:
            raw_k = keys_in[token, channel].to(tla.Float32)
            raw_q = queries[token, channel].to(tla.Float32)
            staged[worker] = raw_k
            staged[1024 + worker] = raw_q
            staged[2048 + worker] = tla.exp(
                lower
                / (
                    1.0
                    + tla.exp(-tla.exp(a) * (decay_logits[token, channel].to(tla.Float32) + dt_vec[channel]))
                )
            )
            staged[3072 + worker] = 1.0 + tla.exp(-gate_logits[token, channel].to(tla.Float32))
            kn = raw_k * raw_k
            qn = raw_q * raw_q
            kn = kn + tla.arch.shuffle_sync_down(kn, 16, 32)
            kn = kn + tla.arch.shuffle_sync_down(kn, 8, 32)
            kn = kn + tla.arch.shuffle_sync_down(kn, 4, 32)
            kn = kn + tla.arch.shuffle_sync_down(kn, 2, 32)
            kn = kn + tla.arch.shuffle_sync_down(kn, 1, 32)
            qn = qn + tla.arch.shuffle_sync_down(qn, 16, 32)
            qn = qn + tla.arch.shuffle_sync_down(qn, 8, 32)
            qn = qn + tla.arch.shuffle_sync_down(qn, 4, 32)
            qn = qn + tla.arch.shuffle_sync_down(qn, 2, 32)
            qn = qn + tla.arch.shuffle_sync_down(qn, 1, 32)
            if channel % 32 == 0:
                sums[token * 8 + channel // 32] = kn
                sums[token * 8 + 4 + channel // 32] = qn
        tla.arch.sync_threads()
        if token < length and channel == 0:
            ks = (sums[token * 8] + sums[token * 8 + 1]) + (sums[token * 8 + 2] + sums[token * 8 + 3])
            qs = (sums[token * 8 + 4] + sums[token * 8 + 5]) + (sums[token * 8 + 6] + sums[token * 8 + 7])
            if cache_mode == 0:
                ks = ks + 1.0e-6
                qs = qs + 1.0e-6
            else:
                if ks <= 0.0:
                    ks = 1.0
                if qs <= 0.0:
                    qs = 1.0
            sums[128 + token] = 1.0 / tla.sqrt(ks)
            sums[136 + token] = 0.08838834764831845 / tla.sqrt(qs)
            staged[4096 + token] = 1.0 + tla.exp(-beta_logits[token, 0].to(tla.Float32))
        tla.arch.sync_threads()
        if token < length:
            staged[worker] = staged[worker] * sums[128 + token]
            staged[1024 + worker] = staged[1024 + worker] * sums[136 + token]
    tla.pipe_barrier(tla.pipes.ALL)


_K_BLOCK = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BLK)
_K_SCALAR = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)


@tla.jit
def advance_verify_rows(values, u, local, staged, previous_keys, readout, packet_shape, length, row, u_base):
    """Advance eight independent value rows per Vector register in token order."""
    save_base = u_base
    if row < 0:
        save_base = tla.Int64(0)
    corrections = tla.make_tensor(u.ptr + save_base, tla.make_layout(packet_shape, tla.make_stride(128, 1)))
    value_ptr = tla.allocate(2112, tla.Float32, tla.AddressSpace.ub, 256)
    packed_v = tla.make_tensor(value_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    packed_u = tla.make_tensor(value_ptr + 1024, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    dots = tla.make_tensor(value_ptr + 2048, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    with tla.vec.func(mode="simt", thread_block_dim=1024):
        tid, _, _ = tla.arch.thread_idx()
        if tid < length * 128:
            packed_v[tid] = values[tid // 128, tid % 128].to(tla.Float32)
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        low8 = tla.create_mask(pattern=tla.mask.VL8, dtype=tla.Float32)
        # Each 32-byte block holds eight key lanes for a single value row.
        # Each of the eight packed corrections is broadcast back across its own block.
        expand = tla.shift_right(tla.arange(dtype=tla.Int32), 3)
        # The inner product of K and Q is shared by every value row of this head.
        for dot_t in tla.range(0, length, 1):
            product = tla.full(0.0, tla.Float32)
            for dot_b in tla.range(0, 16, 1):
                key_seg = dot_t * 16 + dot_b
                kk = tla.tile_view(staged, tla.make_shape(8), tla.make_coord(key_seg)).load(_K_BLOCK)
                qq = tla.tile_view(staged, tla.make_shape(8), tla.make_coord(128 + key_seg)).load(_K_BLOCK)
                product = tla.add(product, tla.mul(kk, qq))
            small_dot = product.reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
            tla.tile_view(dots, tla.make_shape(8), tla.make_coord(dot_t)).store(small_dot, mask=low8)
        for value_group in tla.range(0, 16, 1):
            previous_update = tla.full(0.0, tla.Float32)
            for t in tla.range(0, length, 1):
                pred = tla.full(0.0, tla.Float32)
                read = tla.full(0.0, tla.Float32)
                for block in tla.range(0, 16, 1):
                    key_block = t * 16 + block
                    k = tla.tile_view(staged, tla.make_shape(8), tla.make_coord(key_block)).load(_K_BLOCK)
                    q = tla.tile_view(staged, tla.make_shape(8), tla.make_coord(128 + key_block)).load(_K_BLOCK)
                    decay = tla.tile_view(staged, tla.make_shape(8), tla.make_coord(256 + key_block)).load(_K_BLOCK)
                    last_k = tla.tile_view(previous_keys, tla.make_shape(8), tla.make_coord(key_block)).load(_K_BLOCK)
                    state_tile = tla.tile_view(local, tla.make_shape(64), tla.make_coord(block * 16 + value_group))
                    decayed = tla.mul(tla.add(state_tile.load(), tla.mul(previous_update, last_k)), decay)
                    state_tile.store(decayed)
                    pred = tla.add(pred, tla.mul(decayed, k))
                    read = tla.add(read, tla.mul(decayed, q))
                pred_sum = pred.reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
                read_sum = read.reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
                dot_sum = tla.tile_view(dots, tla.make_shape(8), tla.make_coord(t)).load(_K_BLOCK)
                pack = t * 16 + value_group
                v = tla.tile_view(packed_v, tla.make_shape(8), tla.make_coord(pack)).load(_K_BLOCK)
                beta_den = tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4096 + t)).load(_K_SCALAR)
                update = tla.div(tla.sub(v, pred_sum), beta_den)
                previous_update = tla.gather(update, expand)
                y = tla.add(read_sum, tla.mul(update, dot_sum))
                tla.tile_view(packed_u, tla.make_shape(8), tla.make_coord(pack)).store(update, mask=low8)
                tla.tile_view(readout, tla.make_shape(8), tla.make_coord(pack)).store(y, mask=low8)
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=1024):
        writer, _, _ = tla.arch.thread_idx()
        if writer < length * 128:
            readout[writer] = readout[writer].to(tla.BFloat16).to(tla.Float32)
            if row >= 0:
                corrections[writer // 128, writer % 128] = packed_u[writer]
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def finish_verify_tokens(
    gated,
    kg,
    decay_cache,
    normalized_key_cache,
    keys_in,
    decay_logits,
    staged,
    readout,
    sums,
    norm,
    packet_shape,
    gating_layout,
    current,
    feature,
    length,
    row,
    heads,
    h,
    capacity,
    kg_pitch,
    cache_mode,
    store_raw_gate,
    eps,
):
    """Normalize each completed token and write the caller's requested records."""
    out_seq = tla.make_tensor(gated.ptr + current + feature, gating_layout)
    chk_row = row
    if chk_row < 0:
        chk_row = tla.Int32(0)
    cache_ptr = (
        (chk_row.to(tla.Int64) * heads.to(tla.Int64) + h.to(tla.Int64))
        * capacity.to(tla.Int64)
        * tla.Int64(128)
    )
    key_ptr = chk_row.to(tla.Int64) * kg_pitch + (h * capacity * 256).to(tla.Int64)
    record_layout = tla.make_layout(packet_shape, tla.make_stride(256, 1))
    cache_layout = tla.make_layout(packet_shape, tla.make_stride(128, 1))
    raw_key_record = tla.make_tensor(kg.ptr + key_ptr, record_layout)
    raw_gate_record = tla.make_tensor(kg.ptr + key_ptr + tla.Int64(128), record_layout)
    decay_record = tla.make_tensor(decay_cache.ptr + cache_ptr, cache_layout)
    key_norm_record = tla.make_tensor(normalized_key_cache.ptr + cache_ptr, cache_layout)
    with tla.vec.func(mode="simt", thread_block_dim=1024):
        lane, _, _ = tla.arch.thread_idx()
        token = lane // 128
        channel = lane % 128
        if token < length:
            y = readout[lane]
            v2 = y * y
            v2 = v2 + tla.arch.shuffle_sync_down(v2, 16, 32)
            v2 = v2 + tla.arch.shuffle_sync_down(v2, 8, 32)
            v2 = v2 + tla.arch.shuffle_sync_down(v2, 4, 32)
            v2 = v2 + tla.arch.shuffle_sync_down(v2, 2, 32)
            v2 = v2 + tla.arch.shuffle_sync_down(v2, 1, 32)
            if channel % 32 == 0:
                sums[token * 4 + channel // 32] = v2
        tla.arch.sync_threads()
        if token < length and channel == 0:
            norm_sum = (sums[token * 4] + sums[token * 4 + 1]) + (sums[token * 4 + 2] + sums[token * 4 + 3])
            sums[128 + token] = 1.0 / tla.sqrt(norm_sum / 128.0 + eps)
        tla.arch.sync_threads()
        if token < length:
            out_seq[token, channel] = (
                readout[lane] * sums[128 + token] * norm[channel].to(tla.Float32) / staged[3072 + lane]
            ).to(tla.BFloat16)
            if row >= 0:
                raw_key_record[token, channel] = keys_in[token, channel]
                if store_raw_gate != 0:
                    raw_gate_record[token, channel] = decay_logits[token, channel]
                if cache_mode > 0:
                    decay_record[token, channel] = staged[2048 + lane].to(tla.BFloat16)
                if cache_mode == 2:
                    key_norm_record[token, channel] = staged[lane].to(tla.BFloat16)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def verify_short_chain(
    merged,
    filtered,
    decay_raw,
    gate,
    gated,
    kg,
    u,
    decay_cache,
    normalized_key_cache,
    dt_vec,
    norm,
    local,
    sums,
    a,
    lower,
    eps,
    begin,
    end,
    row,
    heads,
    h,
    capacity,
    width,
    feature,
    kg_pitch,
    u_base,
    cache_mode,
    store_raw_gate, local_head: tla.Constexpr=False, packet=None, rank_store=None,
):
    """Evaluate an ordinary Verify chain while its per-token factors fit on chip."""
    # Four 8 x 128 FP32 planes hold normalized K, scaled Q, decay and the gate denominator.
    # The eight beta denominators follow. A preceding zero key seeds the first state update.
    staged_ptr = tla.allocate(4232, tla.Float32, tla.AddressSpace.ub, 256)
    previous_keys = tla.make_tensor(staged_ptr, tla.make_layout(tla.make_shape(1152), tla.make_stride(1)))
    staged = tla.make_tensor(staged_ptr + 128, tla.make_layout(tla.make_shape(4104), tla.make_stride(1)))
    readout_ptr = tla.allocate(1024, tla.Float32, tla.AddressSpace.ub, 256)
    readout = tla.make_tensor(readout_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    length = end - begin
    current = begin.to(tla.Int64) * width
    filtered_begin = begin.to(tla.Int64) * width * tla.Int64(3) + feature
    packet_shape = tla.make_shape(length, 128)
    recurrent_layout = tla.make_layout(packet_shape, tla.make_stride(tla.Int64(3) * width, 1))
    gating_layout = tla.make_layout(packet_shape, tla.make_stride(width, 1))
    beta_at = begin.to(tla.Int64) * merged.origin_shape[1].to(tla.Int64) + (heads * 384 + h).to(tla.Int64)
    beta_logits = tla.make_tensor(
        merged.ptr + beta_at,
        tla.make_layout(tla.make_shape(length, 1), tla.make_stride(merged.origin_shape[1], 1)),
    )
    if tla.const_expr(local_head):
        queries = head_token_rows(packet, 0)
        keys_in = head_token_rows(packet, 1)
        decay_logits = head_token_rows(rank_store, 0)
        gate_logits = head_token_rows(rank_store, 1)
        values = head_token_rows(packet, 2)
    else:
        queries = tla.make_tensor(filtered.ptr + filtered_begin, recurrent_layout)
        keys_in = tla.make_tensor(filtered.ptr + filtered_begin + width, recurrent_layout)
        decay_logits = tla.make_tensor(decay_raw.ptr + current + feature, gating_layout)
        gate_logits = tla.make_tensor(gate.ptr + current + feature, gating_layout)
        values = tla.make_tensor(filtered.ptr + filtered_begin + width + width, recurrent_layout)
    prepare_verify_tokens(
        queries,
        keys_in,
        decay_logits,
        gate_logits,
        beta_logits,
        dt_vec,
        staged,
        previous_keys,
        sums,
        length,
        a,
        lower,
        cache_mode,
    )
    advance_verify_rows(values, u, local, staged, previous_keys, readout, packet_shape, length, row, u_base)
    finish_verify_tokens(
        gated,
        kg,
        decay_cache,
        normalized_key_cache,
        keys_in,
        decay_logits,
        staged,
        readout,
        sums,
        norm,
        packet_shape,
        gating_layout,
        current,
        feature,
        length,
        row,
        heads,
        h,
        capacity,
        kg_pitch,
        cache_mode,
        store_raw_gate,
        eps,
    )


@tla.jit
def recur(merged: tla.Tensor, filtered: tla.Tensor, decay_raw: tla.Tensor,
          gate: tla.Tensor, gamma: tla.Tensor, a_log: tla.Tensor, bias: tla.Tensor,
          state: tla.Tensor, u: tla.Tensor, kg: tla.Tensor, decay_cache: tla.Tensor, normalized_key_cache: tla.Tensor, starts: tla.Tensor,
          pages: tla.Tensor, rows: tla.Tensor, pending: tla.Tensor, gated: tla.Tensor,
          state_pitch: tla.Int64, u_pitch: tla.Int64, kg_pitch: tla.Int64,
          page_stride: int, heads: int, capacity: int, batch: int, deferred: int,
          mapped: int, cache_mode: int, store_raw_gate: int, lower: float, eps: float, first_head, active_heads, single_pass: tla.Constexpr, local: tla.Tensor, local_head: tla.Constexpr=False, packet=None, rank_store=None):
    state_type = state.ptr.dtype
    vec_ptr = tla.allocate(515, tla.Float32, tla.AddressSpace.ub, 256)
    shared = tla.make_tensor(vec_ptr, tla.make_layout(tla.make_shape(515), tla.make_stride(1)))
    if tla.const_expr(single_pass):
        carry_ptr = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        carry = tla.make_tensor(carry_ptr, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    sums_ptr = tla.allocate(1024, tla.Float32, tla.AddressSpace.ub, 256)
    sums = tla.make_tensor(sums_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    width = heads.to(tla.Int64) * tla.Int64(128)
    norm = vector_at(gamma, 0)
    for task in tla.range(tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx(), batch * active_heads, tla.arch.block_num() * 2):
        b = task // active_heads
        h = first_head + task % active_heads
        feature = (h * 128).to(tla.Int64)
        page = pages[b * page_stride]
        begin = starts[b]
        end = starts[b + 1]
        if page <= 0:
            for pad_t in tla.range(begin, end, 1):
                zero = vector_at(gated, pad_t.to(tla.Int64) * width + feature)
                with tla.vec.func(mode="simt", thread_block_dim=128):
                    pad_lane, _, _ = tla.arch.thread_idx()
                    zero[pad_lane] = tla.BFloat16(0.0)
                tla.pipe_barrier(tla.pipes.ALL)
        elif end > begin:
            row = b
            if mapped != 0:
                row = rows[b]
            page_tile = matrix_at(state, page.to(tla.Int64) * state_pitch + (h * 16384).to(tla.Int64))
            dt_vec = vector_at(bias, feature)
            a = a_log[h]
            do_load = task >= tla.arch.block_num() * 2
            with tla.vec.func(mode="simt", thread_block_dim=1024):
                tid, _, _ = tla.arch.thread_idx()
                if tla.const_expr(single_pass):
                    if tid < 256:
                        carry[tid] = tla.Float32(0.0)
                if tla.const_expr(single_pass):
                    if do_load:
                        for block in tla.range(0, 16, 1):
                            element = block * 1024 + tid
                            local[element] = page_tile[(tid // 8) * 128 + block * 8 + tid % 8].to(tla.Float32)
                else:
                    for block in tla.range(0, 16, 1):
                        element = block * 1024 + tid
                        local[element] = page_tile[(tid // 8) * 128 + block * 8 + tid % 8].to(tla.Float32)
            tla.pipe_barrier(tla.pipes.ALL)
            count = tla.Int32(0)
            if deferred != 0 and row >= 0:
                count = pending[row]
            u_base = row.to(tla.Int64) * u_pitch + (h * capacity * 128).to(tla.Int64)
            kg_base = row.to(tla.Int64) * kg_pitch + (h * capacity * 256).to(tla.Int64)
            cache_base = (row.to(tla.Int64) * heads.to(tla.Int64) + h.to(tla.Int64)) * capacity.to(tla.Int64) * tla.Int64(128)
            for rp in tla.range(0, count, 1):
                old_offset = kg_base + (rp * 256).to(tla.Int64)
                old_key = vector_at(kg, old_offset)
                old_gate = vector_at(kg, old_offset + tla.Int64(128))
                old_decay = vector_at(decay_cache, cache_base + (rp * 128).to(tla.Int64))
                old_normalized = vector_at(normalized_key_cache, cache_base + (rp * 128).to(tla.Int64))
                old_u = vector_at(u, u_base + (rp * 128).to(tla.Int64))
                with tla.vec.func(mode="simt", thread_block_dim=1024):
                    tid0, _, _ = tla.arch.thread_idx()
                    if tid0 < 128:
                        if cache_mode > 0:
                            shared[128 + tid0] = old_decay[tid0].to(tla.Float32)
                        else:
                            shared[128 + tid0] = tla.exp(lower / (1.0 + tla.exp(-tla.exp(a) *
                                (old_gate[tid0].to(tla.Float32) + dt_vec[tid0]))))
                        if cache_mode == 2:
                            shared[tid0] = old_normalized[tid0].to(tla.Float32)
                        else:
                            shared[tid0] = old_key[tid0].to(tla.Float32)
                            seed_norm = shared[tid0] * shared[tid0]
                            seed_norm = seed_norm + tla.arch.shuffle_sync_down(seed_norm, 16, 32)
                            seed_norm = seed_norm + tla.arch.shuffle_sync_down(seed_norm, 8, 32)
                            seed_norm = seed_norm + tla.arch.shuffle_sync_down(seed_norm, 4, 32)
                            seed_norm = seed_norm + tla.arch.shuffle_sync_down(seed_norm, 2, 32)
                            seed_norm = seed_norm + tla.arch.shuffle_sync_down(seed_norm, 1, 32)
                            if tid0 % 32 == 0:
                                sums[tid0 // 32] = seed_norm
                    tla.arch.sync_threads()
                    if cache_mode != 2:
                        if tid0 == 0:
                            seed_sum = (sums[0]+sums[1])+(sums[2]+sums[3])
                            if cache_mode == 0:
                                seed_sum = seed_sum + 1.0e-6
                            elif seed_sum <= 0.0:
                                seed_sum = 1.0
                            shared[512] = 1.0 / tla.sqrt(seed_sum)
                        tla.arch.sync_threads()
                        if tid0 < 128:
                            shared[tid0] = shared[tid0] * shared[512]
                        tla.arch.sync_threads()
                    for block0 in tla.range(0, 16, 1):
                        element0 = block0 * 1024 + tid0
                        col0 = block0 * 8 + tid0 % 8
                        local[element0] = (local[element0] * shared[128 + col0] +
                                          old_u[tid0 // 8] * shared[col0])
                tla.pipe_barrier(tla.pipes.ALL)
            if count > 0:
                with tla.vec.func(mode="simt", thread_block_dim=1024):
                    tid1, _, _ = tla.arch.thread_idx()
                    for block1 in tla.range(0, 16, 1):
                        element1 = block1 * 1024 + tid1
                        page_tile[(tid1 // 8) * 128 + block1 * 8 + tid1 % 8] = local[element1].to(state_type)
                tla.pipe_barrier(tla.pipes.ALL)
            short_chain = False
            if tla.const_expr(single_pass):
                short_chain = end - begin <= 8
            if short_chain:
                verify_short_chain(
                    merged, filtered, decay_raw, gate, gated, kg, u, decay_cache,
                    normalized_key_cache, dt_vec, norm, local, sums, a, lower, eps, begin,
                    end, row, heads, h, capacity, width, feature, kg_pitch, u_base, cache_mode, store_raw_gate, local_head, packet, rank_store,
                )
            else:
                for t in tla.range(begin, end, 1):
                    f = t.to(tla.Int64) * width + feature
                    qf = (t * 3).to(tla.Int64) * width + feature
                    qv = vector_at(filtered, qf)
                    kv = vector_at(filtered, qf + width)
                    vv = vector_at(filtered, qf + width + width)
                    gv = vector_at(decay_raw, f)
                    ov = vector_at(gate, f)
                    dst = vector_at(gated, f)
                    beta_buf = tla.make_tensor(merged.ptr + t.to(tla.Int64) * (heads * 385 + 256).to(tla.Int64) +
                        (heads * 384 + h).to(tla.Int64), tla.make_layout(tla.make_shape(1), tla.make_stride(1)))
                    save_u_base = u_base
                    save_cache_base = cache_base
                    save_kg_base = kg_base
                    if row < 0:
                        save_u_base = tla.Int64(0)
                        save_cache_base = tla.Int64(0)
                        save_kg_base = tla.Int64(0)
                    step = (t - begin).to(tla.Int64)
                    save_u = vector_at(u, save_u_base + step * tla.Int64(128))
                    save_decay = vector_at(decay_cache, save_cache_base + step * tla.Int64(128))
                    save_normalized = vector_at(normalized_key_cache, save_cache_base + step * tla.Int64(128))
                    save_k = vector_at(kg, save_kg_base + step * tla.Int64(256))
                    save_g = vector_at(kg, save_kg_base + step * tla.Int64(256) + tla.Int64(128))
                    with tla.vec.func(mode="simt", thread_block_dim=1024):
                        tid2, _, _ = tla.arch.thread_idx()
                        value_row = tid2 // 8
                        part = tid2 % 8
                        if tid2 < 128:
                            shared[tid2] = kv[tid2].to(tla.Float32)
                            shared[128 + tid2] = tla.exp(lower / (1.0 + tla.exp(-tla.exp(a) *
                                (gv[tid2].to(tla.Float32) + dt_vec[tid2]))))
                            shared[256 + tid2] = qv[tid2].to(tla.Float32)
                            kn = shared[tid2] * shared[tid2]
                            qn = shared[256 + tid2] * shared[256 + tid2]
                            kn = kn + tla.arch.shuffle_sync_down(kn, 16, 32)
                            kn = kn + tla.arch.shuffle_sync_down(kn, 8, 32)
                            kn = kn + tla.arch.shuffle_sync_down(kn, 4, 32)
                            kn = kn + tla.arch.shuffle_sync_down(kn, 2, 32)
                            kn = kn + tla.arch.shuffle_sync_down(kn, 1, 32)
                            qn = qn + tla.arch.shuffle_sync_down(qn, 16, 32)
                            qn = qn + tla.arch.shuffle_sync_down(qn, 8, 32)
                            qn = qn + tla.arch.shuffle_sync_down(qn, 4, 32)
                            qn = qn + tla.arch.shuffle_sync_down(qn, 2, 32)
                            qn = qn + tla.arch.shuffle_sync_down(qn, 1, 32)
                            if tid2 % 32 == 0:
                                sums[tid2 // 32] = kn
                                sums[4 + tid2 // 32] = qn
                        tla.arch.sync_threads()
                        if tid2 == 0:
                            ks = (sums[0]+sums[1])+(sums[2]+sums[3])
                            qs = (sums[4]+sums[5])+(sums[6]+sums[7])
                            if cache_mode == 0:
                                ks = ks + 1.0e-6
                                qs = qs + 1.0e-6
                            else:
                                if ks <= 0.0:
                                    ks = 1.0
                                if qs <= 0.0:
                                    qs = 1.0
                            shared[512] = 1.0 / tla.sqrt(ks)
                            shared[513] = 0.08838834764831845 / tla.sqrt(qs)
                        tla.arch.sync_threads()
                        if tla.const_expr(single_pass):
                            pred_part = tla.Float32(0.0)
                            read_part = tla.Float32(0.0)
                            dot_part = tla.Float32(0.0)
                            previous_u = carry[128 + value_row]
                            for block2 in tla.range(0, 16, 1):
                                col = block2 * 8 + part
                                element = block2 * 1024 + tid2
                                normalized_k = shared[col] * shared[512]
                                scaled_q = shared[256 + col] * shared[513]
                                previous_state = local[element] + previous_u * carry[col]
                                decayed = previous_state * shared[128 + col]
                                local[element] = decayed
                                pred_part = pred_part + decayed * normalized_k
                                read_part = read_part + decayed * scaled_q
                                dot_part = dot_part + normalized_k * scaled_q
                            pred_part = pred_part + tla.arch.shuffle_sync_down(pred_part, 4, 8)
                            pred_part = pred_part + tla.arch.shuffle_sync_down(pred_part, 2, 8)
                            pred_part = pred_part + tla.arch.shuffle_sync_down(pred_part, 1, 8)
                            read_part = read_part + tla.arch.shuffle_sync_down(read_part, 4, 8)
                            read_part = read_part + tla.arch.shuffle_sync_down(read_part, 2, 8)
                            read_part = read_part + tla.arch.shuffle_sync_down(read_part, 1, 8)
                            dot_part = dot_part + tla.arch.shuffle_sync_down(dot_part, 4, 8)
                            dot_part = dot_part + tla.arch.shuffle_sync_down(dot_part, 2, 8)
                            dot_part = dot_part + tla.arch.shuffle_sync_down(dot_part, 1, 8)
                            pred = tla.arch.shuffle_sync(pred_part, 0, 8)
                        else:
                            partial = tla.Float32(0.0)
                            for block2 in tla.range(0, 16, 1):
                                col2 = block2 * 8 + part
                                elem2 = block2 * 1024 + tid2
                                decayed = local[elem2] * shared[128 + col2]
                                local[elem2] = decayed
                                partial = partial + decayed * (shared[col2] * shared[512])
                            partial = partial + tla.arch.shuffle_sync_down(partial, 4, 8)
                            partial = partial + tla.arch.shuffle_sync_down(partial, 2, 8)
                            partial = partial + tla.arch.shuffle_sync_down(partial, 1, 8)
                            pred = tla.arch.shuffle_sync(partial, 0, 8)
                        update = ((vv[value_row].to(tla.Float32) - pred) /
                                  (1.0 + tla.exp(-beta_buf[0].to(tla.Float32))))
                        if part == 0:
                            shared[384 + value_row] = update
                        if tla.const_expr(single_pass):
                            partial_y = read_part + update * dot_part
                        else:
                            partial_y = tla.Float32(0.0)
                            for block_read2 in tla.range(0, 16, 1):
                                col_read2 = block_read2 * 8 + part
                                elem_read2 = block_read2 * 1024 + tid2
                                val = local[elem_read2] + update * (shared[col_read2] * shared[512])
                                local[elem_read2] = val
                                partial_y = partial_y + val * (shared[256 + col_read2] * shared[513])
                            partial_y = partial_y + tla.arch.shuffle_sync_down(partial_y, 4, 8)
                            partial_y = partial_y + tla.arch.shuffle_sync_down(partial_y, 2, 8)
                            partial_y = partial_y + tla.arch.shuffle_sync_down(partial_y, 1, 8)
                        if part == 0:
                            sums[value_row] = partial_y.to(tla.BFloat16).to(tla.Float32)
                        tla.arch.sync_threads()
                        if tid2 < 128:
                            y_lane = sums[tid2]
                            ss = y_lane * y_lane
                            ss = ss + tla.arch.shuffle_sync_down(ss, 16, 32)
                            ss = ss + tla.arch.shuffle_sync_down(ss, 8, 32)
                            ss = ss + tla.arch.shuffle_sync_down(ss, 4, 32)
                            ss = ss + tla.arch.shuffle_sync_down(ss, 2, 32)
                            ss = ss + tla.arch.shuffle_sync_down(ss, 1, 32)
                            if tid2 % 32 == 0:
                                sums[128 + tid2 // 32] = ss
                        tla.arch.sync_threads()
                        if tid2 == 0:
                            norm_sum = (sums[128] + sums[129]) + (sums[130] + sums[131])
                            shared[514] = 1.0 / tla.sqrt(norm_sum / 128.0 + eps)
                        tla.arch.sync_threads()
                        if tid2 < 128:
                            if tla.const_expr(single_pass):
                                carry[tid2] = shared[tid2] * shared[512]
                                carry[128 + tid2] = shared[384 + tid2]
                            dst[tid2] = (sums[tid2] * shared[514] * norm[tid2].to(tla.Float32) /
                                        (1.0 + tla.exp(-ov[tid2].to(tla.Float32)))).to(tla.BFloat16)
                            if tla.const_expr(single_pass):
                                if row >= 0:
                                    save_u[tid2] = shared[384 + tid2]
                                    save_k[tid2] = kv[tid2]
                                    if store_raw_gate != 0:
                                        save_g[tid2] = gv[tid2]
                                    if cache_mode > 0:
                                        save_decay[tid2] = shared[128 + tid2].to(tla.BFloat16)
                                    if cache_mode == 2:
                                        save_normalized[tid2] = (shared[tid2] * shared[512]).to(tla.BFloat16)
                    tla.pipe_barrier(tla.pipes.ALL)
                    if tla.const_expr(not single_pass):
                        if row >= 0:
                            step = (t - begin).to(tla.Int64)
                            u_out = vector_at(u, u_base + step * tla.Int64(128))
                            decay_out = vector_at(decay_cache, cache_base + step * tla.Int64(128))
                            normalized_out = vector_at(normalized_key_cache, cache_base + step * tla.Int64(128))
                            k_out = vector_at(kg, kg_base + step * tla.Int64(256))
                            g_out = vector_at(kg, kg_base + step * tla.Int64(256) + tla.Int64(128))
                            with tla.vec.func(mode="simt", thread_block_dim=128):
                                wl, _, _ = tla.arch.thread_idx()
                                u_out[wl] = shared[384 + wl]
                                k_out[wl] = kv[wl]
                                if store_raw_gate != 0:
                                    g_out[wl] = gv[wl]
                                if cache_mode > 0:
                                    decay_out[wl] = shared[128 + wl].to(tla.BFloat16)
                                if cache_mode == 2:
                                    normalized_out[wl] = (shared[wl] * shared[512]).to(tla.BFloat16)
                            tla.pipe_barrier(tla.pipes.ALL)

@tla.jit
def barrier_c(group, release, arrive):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_wait_flag(arrive, tla.arch.SCALAR, aiv_id=0)
    tla.cross_core_wait_flag(arrive, tla.arch.SCALAR, aiv_id=1)
    tla.cross_core_set_flag(group, tla.arch.FIX)
    tla.cross_core_wait_flag(group, tla.arch.SCALAR)
    tla.cross_core_set_flag(release, tla.arch.FIX, aiv_id=0)
    tla.cross_core_set_flag(release, tla.arch.FIX, aiv_id=1)


@tla.jit
def barrier_v(release, arrive):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_set_flag(arrive, tla.arch.MTE3, aiv_id=0)
    tla.cross_core_set_flag(arrive, tla.arch.MTE3, aiv_id=1)
    tla.cross_core_wait_flag(release, tla.arch.SCALAR, aiv_id=0)
    tla.cross_core_wait_flag(release, tla.arch.SCALAR, aiv_id=1)


@tla.jit
def finish_cube_group(group):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_set_flag(group, tla.arch.FIX)
    tla.cross_core_wait_flag(group, tla.arch.SCALAR)


@tla.jit
def publish_projection(group, event):
    finish_cube_group(group)
    tla.cross_core_set_flag(event, tla.arch.FIX, aiv_id=0)
    tla.cross_core_set_flag(event, tla.arch.FIX, aiv_id=1)


@tla.jit
def take_projection(event):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_wait_flag(event, tla.arch.SCALAR, aiv_id=0)
    tla.cross_core_wait_flag(event, tla.arch.SCALAR, aiv_id=1)


@tla.jit
def publish_gated(group, event):
    tla.pipe_barrier(tla.pipes.ALL)
    tla.cross_core_set_flag(group, tla.arch.MTE3)
    tla.cross_core_wait_flag(group, tla.arch.SCALAR)
    tla.cross_core_set_flag(event, tla.arch.MTE3, aiv_id=0)
    tla.cross_core_set_flag(event, tla.arch.MTE3, aiv_id=1)


@tla.jit
def take_gated(event):
    tla.cross_core_wait_flag(event, tla.arch.SCALAR, aiv_id=0)
    tla.cross_core_wait_flag(event, tla.arch.SCALAR, aiv_id=1)


@tla.jit
def guarded_low_rank(fa: tla.Tensor, ga: tla.Tensor, wf: tla.Tensor, wg: tla.Tensor, buf: tla.Tensor, first, head_count, rank_store: tla.Tensor, merged_width):
    core = tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx()
    token_count = fa.origin_shape[0]
    if core < head_count:
        h = first + core
        info = rank_store.ptr + 2048
        small = tla.make_tensor(info, tla.make_layout(tla.make_shape(2048), tla.make_stride(1)))
        layout = tla.make_layout(tla.make_shape(1, 16384), tla.make_stride(16384, 1), layoutTag=tla.arch.RowMajor)
        rank_src_f = tla.make_tensor(fa.ptr, tla.make_layout(tla.make_shape(8, 128), tla.make_stride(merged_width, 1)))
        rank_dst_f = head_token_rows(rank_store, 0)
        source_weight_f = tla.make_tensor(wf.ptr + h.to(tla.Int64) * tla.Int64(16384), layout)
        df = tla.make_tensor(buf.ptr + 0, layout)
        tla.copy(df, source_weight_f)
        rank_src_g = tla.make_tensor(ga.ptr, tla.make_layout(tla.make_shape(8, 128), tla.make_stride(merged_width, 1)))
        rank_dst_g = head_token_rows(rank_store, 1)
        source_weight_g = tla.make_tensor(wg.ptr + h.to(tla.Int64) * tla.Int64(16384), layout)
        dg = tla.make_tensor(buf.ptr + 16384, layout)
        tla.copy(dg, source_weight_g)
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            tid, _, _ = tla.arch.thread_idx()
            if tid < token_count * 128:
                small[0 + tid] = rank_src_f[tid // 128, tid % 128]
                small[1024 + tid] = rank_src_g[tid // 128, tid % 128]
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=1024):
            lane_id, _, _ = tla.arch.thread_idx()
            channel = lane_id // 8
            lane = lane_id % 8
            for group_t in tla.range(0, (token_count + 1) // 2, 1):
                t0 = group_t * 2 + 0
                sum_f0 = tla.Float32(0.0)
                sum_g0 = tla.Float32(0.0)
                t1 = group_t * 2 + 1
                if t1 >= token_count:
                    t1 = group_t * 2
                sum_f1 = tla.Float32(0.0)
                sum_g1 = tla.Float32(0.0)
                for k8 in tla.range(0, 16, 1):
                    k = k8 * 8 + lane
                    wt_f = buf[0 + channel * 128 + k].to(tla.Float32)
                    sum_f0 = sum_f0 + wt_f * small[0 + t0 * 128 + k].to(tla.Float32)
                    sum_f1 = sum_f1 + wt_f * small[0 + t1 * 128 + k].to(tla.Float32)
                    wt_g = buf[16384 + channel * 128 + k].to(tla.Float32)
                    sum_g0 = sum_g0 + wt_g * small[1024 + t0 * 128 + k].to(tla.Float32)
                    sum_g1 = sum_g1 + wt_g * small[1024 + t1 * 128 + k].to(tla.Float32)
                sum_f0 = sum_f0 + tla.arch.shuffle_sync_down(sum_f0, 4, 8)
                sum_f0 = sum_f0 + tla.arch.shuffle_sync_down(sum_f0, 2, 8)
                sum_f0 = sum_f0 + tla.arch.shuffle_sync_down(sum_f0, 1, 8)
                if lane == 0 and group_t * 2 + 0 < token_count:
                    rank_dst_f[t0,channel] = sum_f0.to(tla.BFloat16)
                sum_f1 = sum_f1 + tla.arch.shuffle_sync_down(sum_f1, 4, 8)
                sum_f1 = sum_f1 + tla.arch.shuffle_sync_down(sum_f1, 2, 8)
                sum_f1 = sum_f1 + tla.arch.shuffle_sync_down(sum_f1, 1, 8)
                if lane == 0 and group_t * 2 + 1 < token_count:
                    rank_dst_f[t1,channel] = sum_f1.to(tla.BFloat16)
                sum_g0 = sum_g0 + tla.arch.shuffle_sync_down(sum_g0, 4, 8)
                sum_g0 = sum_g0 + tla.arch.shuffle_sync_down(sum_g0, 2, 8)
                sum_g0 = sum_g0 + tla.arch.shuffle_sync_down(sum_g0, 1, 8)
                if lane == 0 and group_t * 2 + 0 < token_count:
                    rank_dst_g[t0,channel] = sum_g0.to(tla.BFloat16)
                sum_g1 = sum_g1 + tla.arch.shuffle_sync_down(sum_g1, 4, 8)
                sum_g1 = sum_g1 + tla.arch.shuffle_sync_down(sum_g1, 2, 8)
                sum_g1 = sum_g1 + tla.arch.shuffle_sync_down(sum_g1, 1, 8)
                if lane == 0 and group_t * 2 + 1 < token_count:
                    rank_dst_g[t1,channel] = sum_g1.to(tla.BFloat16)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def partial_load_state(local,state,pages,starts,state_pitch,index_stride,batch,vfirst,vgroup):
    chain = tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx()
    if chain < batch * vgroup:
        b = chain // vgroup
        h = vfirst + chain % vgroup
        page = pages[b * index_stride]
        if page > 0 and starts[b + 1] > starts[b]:
            page_tile = matrix_at(state, page.to(tla.Int64) * state_pitch + (h * 16384).to(tla.Int64))
            with tla.vec.func(mode="simt", thread_block_dim=1024):
                tid, _, _ = tla.arch.thread_idx()
                for block in tla.range(0, 16, 1):
                    element = block * 1024 + tid
                    local[element] = page_tile[(tid // 8) * 128 + block * 8 + tid % 8].to(tla.Float32)


@tla.kernel
def glm_verify(x: tla.Tensor, wi: tla.Tensor, wf: tla.Tensor, wg: tla.Tensor, wo: tla.Tensor,
               coeff: tla.Tensor, a_log: tla.Tensor, bias: tla.Tensor, gamma: tla.Tensor,
               conv: tla.Tensor, state: tla.Tensor, u: tla.Tensor, kg: tla.Tensor, decay_cache: tla.Tensor, normalized_key_cache: tla.Tensor, starts: tla.Tensor,
               pages: tla.Tensor, counts: tla.Tensor, rows: tla.Tensor, pending: tla.Tensor,
               out: tla.Tensor, merged: tla.Tensor, fa: tla.Tensor, ga: tla.Tensor, raw: tla.Tensor,
               gate: tla.Tensor, filtered: tla.Tensor, gated: tla.Tensor,
               conv_page: tla.Int64, conv_channel: tla.Int64, conv_time: tla.Int64,
               state_pitch: tla.Int64, u_pitch: tla.Int64, kg_pitch: tla.Int64,
               index_stride: int, heads: int, capacity: int, batch: int,
               deferred: int, mapped: int, cache_mode: int, store_raw_gate: int, lower: float, eps: float, single_pass: tla.Constexpr, short_weights: tla.Constexpr=False, overlap_heads: tla.Constexpr=False, batch_weight_order: tla.Constexpr=False):
    l1_even = tla.flag("l1_even_free", tla.arch.MTE1, tla.arch.MTE2)
    l1_odd = tla.flag("l1_odd_free", tla.arch.MTE1, tla.arch.MTE2)
    l0_even = tla.flag("l0_even_free", tla.arch.CUBE, tla.arch.MTE1)
    l0_odd = tla.flag("l0_odd_free", tla.arch.CUBE, tla.arch.MTE1)
    l1_ready = tla.flag("l1_ready", tla.arch.MTE2, tla.arch.MTE1)
    l0_ready = tla.flag("l0_ready", tla.arch.MTE1, tla.arch.CUBE)
    prefix_event = tla.flag("weight_half_ready", tla.arch.MTE2, tla.arch.MTE1)
    acc_ready = tla.flag("acc_ready", tla.arch.CUBE, tla.arch.FIX)
    acc_free = tla.flag("acc_free", tla.arch.FIX, tla.arch.CUBE)
    cube_group = tla.cross_flag("cube_group", mode=0)
    c2v = tla.cross_flag("from_cube", mode=4)
    v2c = tla.cross_flag("from_vector", mode=4)
    if tla.const_expr(overlap_heads):
        vec_done = tla.cross_flag("all_gated_writers", mode=0)
        head_a_all = tla.cross_flag("head_a_all", mode=4)
        head_b_all = tla.cross_flag("head_b_all", mode=4)
        gated_a_all = tla.cross_flag("gated_a_all", mode=4)
        gated_b_all = tla.cross_flag("gated_b_all", mode=4)
    a1 = tla.allocate(4 * 16 * 1024, tla.BFloat16, tla.AddressSpace.l1, 512)
    b1 = tla.allocate(3 * 1024 * 64, tla.BFloat16, tla.AddressSpace.l1, 512)
    a0 = tla.allocate(2 * 16 * 256, tla.BFloat16, tla.AddressSpace.l0a, 512)
    b0 = tla.allocate(2 * 256 * 64, tla.BFloat16, tla.AddressSpace.l0b, 512)
    if tla.const_expr(single_pass):
        # Short M: retain up to three output tiles per core across the Vector wave.
        c0 = tla.allocate(3 * 16 * 64, tla.Float32, tla.AddressSpace.l0c, 1024)
    else:
        c0 = tla.allocate(16 * 64, tla.Float32, tla.AddressSpace.l0c, 1024)
    large_short_input = False
    if tla.const_expr(single_pass):
        input_elements = wi.origin_shape[0].to(tla.Int64) * wi.origin_shape[1].to(tla.Int64)
        limit = tla.Int64(67108864)
        large_short_input = x.origin_shape[0] <= 16 and input_elements > limit
    batch_weight_reuse = False
    if tla.const_expr(batch_weight_order and single_pass):
        batch_weight_reuse = (
            batch >= 3 and batch <= 50 and heads == 64 and capacity == 6
            and x.origin_shape[0] == 6 * batch and x.origin_shape[1] == 4096
            and deferred == 0 and mapped == 0 and cache_mode == 2 and store_raw_gate == 0
            and tla.arch.block_num() <= 32
        )
    group_width = heads
    if heads >= 16 and heads % 16 == 0:
        group_width = (heads + 1) // 2
    first_group = group_width
    if tla.const_expr(single_pass):
        if heads >= 32 and heads % 16 == 0 and batch > 0:
            # Leave a full wave of independent state chains for the last Vector group.
            capacity_heads = ((2 * tla.arch.block_num()) // batch // 8) * 8
            if capacity_heads >= group_width:
                first_group = heads - capacity_heads
                if first_group < 8:
                    first_group = tla.Int32(8)
            if large_short_input:
                # A larger ready K prefix lets Cube start more of Wo during the last Vector wave.
                first_group = (heads // 16) * 8
    waves = (heads + group_width - 1) // group_width
    p = heads * 128
    cut = first_group // 8
    output_tiles = ((x.origin_shape[0] + 15) // 16) * ((out.origin_shape[1] + 63) // 64)
    split_output = waves == 2 and first_group % 8 == 0 and output_tiles <= 3 * tla.arch.block_num()
    # Move a single Q tile to the otherwise idle AIVs when it removes a Cube wave.
    first_projection_tiles = (heads + 256 + 63) // 64 + 6 * first_group
    offload_q = (large_short_input and heads % 64 == 0 and x.origin_shape[0] <= 8
                 and x.origin_shape[1] <= 4096 and x.origin_shape[1] % 64 == 0
                 and first_projection_tiles % tla.arch.block_num() == 1)
    # Each active Vector core owns one complete head throughout a wave.
    vector_gate = (
        large_short_input and heads % 64 == 0 and batch == 1 and x.origin_shape[0] <= 8
        and group_width <= 2 * tla.arch.block_num() and first_group == group_width
    )
    early_heads = 8
    ready_round = ((heads + 319) // 64 + 6 * early_heads + tla.arch.block_num() - 1) // tla.arch.block_num()
    with tla.cube():
        if tla.const_expr(overlap_heads):
            project(x, wi, merged, 0, first_group * 128, p, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, True, 0, 0, single_pass, offload_q, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, publish_early=True, cube_group=cube_group, c2v=c2v, v2c=v2c, ready_round=ready_round, batch_weight_reuse=batch_weight_reuse)
            publish_projection(cube_group,head_a_all)
            project(x, wi, merged, first_group * 128, (heads-first_group) * 128, p, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, single_pass, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, reuse_input=True, batch_weight_reuse=batch_weight_reuse)
            publish_projection(cube_group,head_b_all)
            take_gated(gated_a_all)
        else:
            # A packed row can share a cache line between beta and the last V channels.
            # Finish the whole projection before Vector reads any such row.
            if heads % 64 == 0:
                if tla.const_expr(single_pass):
                    project(x, wi, merged, 0, first_group * 128, p, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, True, 0, 0, single_pass, offload_q, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
                else:
                    project(x, wi, merged, 3 * p, heads + 256, 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, single_pass, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
            else:
                project(x, wi, merged, 0, heads * 385 + 256, 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, single_pass, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
            barrier_c(cube_group, c2v, v2c)
            if heads % 16 != 0:
                barrier_c(cube_group, c2v, v2c)
            project(fa, wf, raw, 0, p, 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
            if tla.const_expr(not single_pass):
                project(ga, wg, gate, 0, p, 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
            for wave in tla.range(0, waves, 1):
                first = wave * first_group
                group = heads - first
                if wave == 0:
                    group = first_group
                if tla.const_expr(single_pass):
                    if not vector_gate:
                        project(ga, wg, gate, first * 128, group * 128, 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
                if heads % 64 == 0:
                    if tla.const_expr(single_pass):
                        if wave > 0:
                            project(x, wi, merged, first * 128, group * 128, p, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, single_pass, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
                    else:
                        project(x, wi, merged, first * 128, group * 128, p, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, False, False, 0, 0, single_pass, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
                barrier_c(cube_group, c2v, v2c)
        if tla.const_expr(single_pass):
            # The initial Wo panels are independent of the gated activation produced by Vector.
            first_tile = tla.arch.block_idx()
            column_tiles = (wo.origin_shape[1] + 63) // 64
            panel = first_tile % column_tiles
            if batch_weight_reuse:
                panel = first_tile // ((x.origin_shape[0] + 15) // 16)
            if split_output:
                project(gated, wo, out, 0, wo.origin_shape[1], 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, True, False, False, 1, cut, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
            if split_output and large_short_input and not short_weights:
                # Warm the remaining Wo panels while Vector finishes the final head group.
                remaining_tiles = (p + 1023) // 1024
                for task in tla.range(first_tile, output_tiles, tla.arch.block_num()):
                    cold_panel = task % column_tiles
                    start_k = cut
                    if task == first_tile:
                        start_k = cut + 3
                    stop_k = start_k + 4
                    if stop_k > remaining_tiles:
                        stop_k = remaining_tiles
                    for warm_k in tla.range(start_k, stop_k, 1):
                        future_weight = tla.tile_view(wo, tla.make_shape(1024, 64), tla.make_coord(warm_k, cold_panel))
                        scratch_weight = tla.make_tensor_like(b1, future_weight)
                        if tla.const_expr(short_weights):
                            if 2 * cold_panel < column_tiles:
                                tla.copy(scratch_weight, future_weight)
                        else:
                            tla.copy(scratch_weight, future_weight)
            if split_output and first_tile < output_tiles and (cut + 2) * 1024 < p:
                third_weight = tla.tile_view(wo, tla.make_shape(1024, 64), tla.make_coord(cut + 2, panel))
                third_slot = tla.make_tensor_like(b1 + 2 * (1024 * 64), third_weight)
                copy_output_weight(third_slot, third_weight, panel, column_tiles, short_weights, overlap_heads, cut + 2)
            if first_tile < output_tiles:
                for slot in tla.range(0, 2, 1):
                    j = slot
                    if split_output:
                        j = cut + slot
                    if j * 1024 < p:
                        weight = tla.tile_view(wo, tla.make_shape(1024, 64), tla.make_coord(j, panel))
                        l1_weight = tla.make_tensor_like(b1 + (j % 2) * (1024 * 64), weight)
                        copy_output_weight(l1_weight, weight, panel, column_tiles, short_weights, overlap_heads, j)
        if tla.const_expr(overlap_heads):
            take_gated(gated_b_all)
        else:
            barrier_c(cube_group, c2v, v2c)
        if tla.const_expr(single_pass):
            if split_output:
                project(gated, wo, out, 0, wo.origin_shape[1], 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, True, True, False, 2, cut, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
            else:
                project(gated, wo, out, 0, wo.origin_shape[1], 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, single_pass, False, 0, 0, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
        else:
            project(gated, wo, out, 0, wo.origin_shape[1], 0, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, single_pass, single_pass, False, 0, 0, short_weights=short_weights, release_half=overlap_heads, prefix_event=prefix_event, batch_weight_reuse=batch_weight_reuse)
    with tla.vector():
        state_ptr = tla.allocate(16384, tla.Float32, tla.AddressSpace.ub, 256)
        local = tla.make_tensor(state_ptr, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
        row_scratch = tla.allocate(8 * 4096, tla.BFloat16, tla.AddressSpace.ub, 256)
        ub_rows = tla.make_tensor(row_scratch, tla.make_layout(tla.make_shape(32768), tla.make_stride(1)))
        if tla.const_expr(overlap_heads):
            # Two BF16 input planes and two BF16 output planes occupy the former
            # 8 KiB FP32 input scratch. The Q/K/V planes reuse the retired weight buffer.
            rank_ptr = tla.allocate(4096, tla.BFloat16, tla.AddressSpace.ub, 256)
            rank_store = tla.make_tensor(rank_ptr, tla.make_layout(tla.make_shape(4096), tla.make_stride(1)))
        else:
            rank_store = ub_rows
        if offload_q:
            early_vector_q(x, wi, merged, ub_rows)
        if tla.const_expr(not overlap_heads):
            barrier_v(c2v, v2c)
            if heads % 16 != 0:
                split_low_rank(merged, fa, ga, heads)
                barrier_v(c2v, v2c)
        for wave in tla.range(0, waves, 1):
            vfirst = wave * first_group
            vgroup = heads - vfirst
            if wave == 0:
                vgroup = first_group
            if tla.const_expr(overlap_heads):
                worker = tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx()
                partial_load_state(local,state,pages,starts,state_pitch,index_stride,batch,vfirst,vgroup)
                if wave==0:
                    barrier_v(c2v,v2c)
                guarded_low_rank(fa, ga, wf, wg, ub_rows, vfirst, vgroup, rank_store, merged.origin_shape[1])
                if wave==0:
                    if worker>=early_heads:
                        take_projection(head_a_all)
                else:
                    take_projection(head_b_all)
            else:
                if tla.const_expr(single_pass):
                    partial_load_state(local, state, pages, starts, state_pitch, index_stride, batch, vfirst, vgroup)
                if vector_gate and wave > 0:
                    expand_output_gate(ga, wg, gate, ub_rows, merged.origin_shape[1], vfirst, vgroup)
                barrier_v(c2v, v2c)
                if vector_gate and wave == 0:
                    expand_output_gate(ga, wg, gate, ub_rows, merged.origin_shape[1], vfirst, vgroup)
            if tla.const_expr(single_pass):
                convolve_qkv(merged, coeff, conv, filtered, starts, pages, counts, rows, pending,
                         conv_page, conv_channel, conv_time, index_stride, batch, heads,
                         deferred, mapped, vfirst, vgroup, overlap_heads, ub_rows)
            else:
                convolve(merged, coeff, conv, filtered, starts, pages, counts, rows, pending,
                         conv_page, conv_channel, conv_time, index_stride, batch, heads,
                         deferred, mapped, vfirst, vgroup)
            recur(merged, filtered, raw, gate, gamma, a_log, bias, state, u, kg, decay_cache, normalized_key_cache, starts,
                  pages, rows, pending, gated, state_pitch, u_pitch, kg_pitch, index_stride,
                  heads, capacity, batch, deferred, mapped, cache_mode, store_raw_gate, lower, eps, vfirst, vgroup, single_pass, local, overlap_heads, ub_rows, rank_store)
            if tla.const_expr(overlap_heads):
                if wave == 0:
                    if worker < early_heads:
                        take_projection(head_a_all)
                    publish_gated(vec_done, gated_a_all)
                else:
                    publish_gated(vec_done, gated_b_all)
        if tla.const_expr(not overlap_heads):
            barrier_v(c2v, v2c)


# Static main-case implementation; the original implementation above is preserved.

_COEFF_SCALAR_STORE = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32)
_V_BF16_LOAD = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
_V_BF16_STORE = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
_V_UPCAST = tla.params.CastParams()
_V_DOWNCAST = tla.params.CastParams(sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_RINT)
_P_BF16_LOAD = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
_P_BETA_LOAD = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
_P_UPCAST = tla.params.CastParams()

@tla.jit
def convolve_qkv_static_shape(merged: tla.Tensor, coeff: tla.Tensor, conv: tla.Tensor, filtered: tla.Tensor, starts: tla.Tensor, pages: tla.Tensor, counts: tla.Tensor, records: tla.Tensor, pending: tla.Tensor, page_stride: tla.Int64, channel_stride: tla.Int64, time_stride: tla.Int64, index_stride: int, batch: int, heads: int, deferred: int, mapped: int, first_head, active_heads, local_head: tla.Constexpr=False, packet=None):
    width = (heads * 384).to(tla.Int64)
    for chain in tla.range(tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx(), batch * active_heads, tla.arch.block_num() * 2):
        b = chain // active_heads
        head = first_head + chain % active_heads
        feature = (head * 128).to(tla.Int64)
        page = pages[b * index_stride]
        begin = starts[b]
        end = starts[b + 1]
        if page > 0 and end > begin:
            offset = tla.Int32(0)
            if deferred != 0:
                record = records[b]
                if record >= 0:
                    previous = pending[record]
                    if previous > 0:
                        offset = previous - 1
            else:
                accepted = counts[b]
                if accepted > 0:
                    offset = accepted - 1
            base = page.to(tla.Int64) * page_stride + feature * channel_stride
            weights = tla.make_tensor(coeff.ptr + feature * tla.Int64(4), tla.make_layout(tla.make_shape(3, 512), tla.make_stride(heads * 512, 1)))
            channel_layout = tla.make_layout(tla.make_shape(3, 128), tla.make_stride((heads * 128).to(tla.Int64) * channel_stride, channel_stride))
            first = base + offset.to(tla.Int64) * time_stride
            h0 = tla.make_tensor(conv.ptr + first, channel_layout)
            h1 = tla.make_tensor(conv.ptr + first + time_stride, channel_layout)
            h2 = tla.make_tensor(conv.ptr + first + time_stride + time_stride, channel_layout)
            d0 = tla.make_tensor(conv.ptr + base, channel_layout)
            d1 = tla.make_tensor(conv.ptr + base + time_stride, channel_layout)
            length = end - begin
            shape = tla.make_shape(length, 128)
            source_q = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * tla.Int64(merged.origin_shape[1]) + feature, tla.make_layout(shape, tla.make_stride(merged.origin_shape[1], 1)))
            window_q = tla.make_tensor(conv.ptr + base + time_stride + time_stride, tla.make_layout(shape, tla.make_stride(time_stride, channel_stride)))
            source_k = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * tla.Int64(merged.origin_shape[1]) + feature + (heads * 128).to(tla.Int64), tla.make_layout(shape, tla.make_stride(merged.origin_shape[1], 1)))
            window_k = tla.make_tensor(conv.ptr + base + time_stride + time_stride + (heads * 128).to(tla.Int64) * channel_stride, tla.make_layout(shape, tla.make_stride(time_stride, channel_stride)))
            source_v = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * tla.Int64(merged.origin_shape[1]) + feature + (heads * 256).to(tla.Int64), tla.make_layout(shape, tla.make_stride(merged.origin_shape[1], 1)))
            if tla.const_expr(local_head):
                output_q = head_token_rows(packet, 0)
                output_k = head_token_rows(packet, 1)
                output_v = head_token_rows(packet, 2)
            else:
                output_q = tla.make_tensor(filtered.ptr + begin.to(tla.Int64) * width + feature, tla.make_layout(shape, tla.make_stride(width, 1)))
                output_k = tla.make_tensor(filtered.ptr + begin.to(tla.Int64) * width + feature + (heads * 128).to(tla.Int64), tla.make_layout(shape, tla.make_stride(width, 1)))
                output_v = tla.make_tensor(filtered.ptr + begin.to(tla.Int64) * width + feature + (heads * 256).to(tla.Int64), tla.make_layout(shape, tla.make_stride(width, 1)))
            window_v = tla.make_tensor(conv.ptr + base + time_stride + time_stride + (heads * 256).to(tla.Int64) * channel_stride, tla.make_layout(shape, tla.make_stride(time_stride, channel_stride)))
            with tla.vec.func(mode='simt', thread_block_dim=512):
                (worker, _, _) = tla.arch.thread_idx()
                if worker < 384:
                    component = worker // 128
                    lane = worker % 128
                    prev0 = h0[component, lane]
                    prev1 = h1[component, lane]
                    prev2 = h2[component, lane]
                    d0[component, lane] = prev1
                    d1[component, lane] = prev2
                    c0 = weights[component, lane * 4]
                    c1 = weights[component, lane * 4 + 1]
                    c2 = weights[component, lane * 4 + 2]
                    c3 = weights[component, lane * 4 + 3]
                    for t in tla.range(0, length, 1):
                        x = tla.BFloat16(0.0)
                        if component == 0:
                            x = source_q[t, lane]
                        elif component == 1:
                            x = source_k[t, lane]
                        else:
                            x = source_v[t, lane]
                        z = prev0.to(tla.Float32) * c0 + prev1.to(tla.Float32) * c1 + prev2.to(tla.Float32) * c2 + x.to(tla.Float32) * c3
                        result = (z / (1.0 + tla.exp(-z))).to(tla.BFloat16)
                        if component == 0:
                            output_q[t, lane] = result
                            window_q[t, lane] = x
                        elif component == 1:
                            output_k[t, lane] = result
                            window_k[t, lane] = x
                        else:
                            output_v[t, lane] = result
                            window_v[t, lane] = x
                        prev0 = prev1
                        prev1 = prev2
                        prev2 = x
            tla.pipe_barrier(tla.pipes.ALL)

@tla.jit
def verify_short_chain_static_shape(merged, filtered, decay_raw, gate, gated, kg, u, decay_cache, normalized_key_cache, dt_vec, norm, local, sums, a, lower, eps, begin, end, row, heads, h, capacity, width, feature, kg_pitch, u_base, cache_mode, store_raw_gate, local_head: tla.Constexpr=False, packet=None, rank_store=None):
    """Evaluate an ordinary Verify chain while its per-token factors fit on chip."""
    staged_ptr = tla.allocate(4232, tla.Float32, tla.AddressSpace.ub, 256)
    previous_keys = tla.make_tensor(staged_ptr, tla.make_layout(tla.make_shape(1152), tla.make_stride(1)))
    staged = tla.make_tensor(staged_ptr + 128, tla.make_layout(tla.make_shape(4104), tla.make_stride(1)))
    readout_ptr = tla.allocate(1024, tla.Float32, tla.AddressSpace.ub, 256)
    readout = tla.make_tensor(readout_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    length = end - begin
    current = begin.to(tla.Int64) * width
    filtered_begin = begin.to(tla.Int64) * width * tla.Int64(3) + feature
    packet_shape = tla.make_shape(length, 128)
    recurrent_layout = tla.make_layout(packet_shape, tla.make_stride(tla.Int64(3) * width, 1))
    gating_layout = tla.make_layout(packet_shape, tla.make_stride(width, 1))
    beta_at = begin.to(tla.Int64) * tla.Int64(merged.origin_shape[1]) + (heads * 384 + h).to(tla.Int64)
    beta_logits = tla.make_tensor(merged.ptr + beta_at, tla.make_layout(tla.make_shape(length, 1), tla.make_stride(merged.origin_shape[1], 1)))
    if tla.const_expr(local_head):
        queries = head_token_rows(packet, 0)
        keys_in = head_token_rows(packet, 1)
        decay_logits = head_token_rows(rank_store, 0)
        gate_logits = head_token_rows(rank_store, 1)
        values = head_token_rows(packet, 2)
    else:
        queries = tla.make_tensor(filtered.ptr + filtered_begin, recurrent_layout)
        keys_in = tla.make_tensor(filtered.ptr + filtered_begin + width, recurrent_layout)
        decay_logits = tla.make_tensor(decay_raw.ptr + current + feature, gating_layout)
        gate_logits = tla.make_tensor(gate.ptr + current + feature, gating_layout)
        values = tla.make_tensor(filtered.ptr + filtered_begin + width + width, recurrent_layout)
    prepare_verify_tokens(queries, keys_in, decay_logits, gate_logits, beta_logits, dt_vec, staged, previous_keys, sums, length, a, lower, cache_mode)
    advance_verify_rows(values, u, local, staged, previous_keys, readout, packet_shape, length, row, u_base)
    finish_verify_tokens(gated, kg, decay_cache, normalized_key_cache, keys_in, decay_logits, staged, readout, sums, norm, packet_shape, gating_layout, current, feature, length, row, heads, h, capacity, kg_pitch, cache_mode, store_raw_gate, eps)

@tla.jit
def prepare_coefficients_simd(staged, weighted_qk, coefficients):
    """Weighted Q/K plus lower-triangular K/K and Q/K interactions for Q=6."""
    with tla.vec.func(mode='simd'):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        zero = tla.full(0.0, tla.Float32)
        tla.tile_view(coefficients, tla.make_shape(64), tla.make_coord(0)).store(zero)
        tla.tile_view(coefficients, tla.make_shape(64), tla.make_coord(1)).store(zero)
        for pad in tla.range(0, 4, 1):
            tla.tile_view(weighted_qk, tla.make_shape(64), tla.make_coord(12 + pad)).store(zero)
            tla.tile_view(weighted_qk, tla.make_shape(64), tla.make_coord(28 + pad)).store(zero)
        prefix0 = tla.full(1.0, tla.Float32)
        prefix1 = tla.full(1.0, tla.Float32)
        for token in tla.range(0, 6, 1):
            k0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(2 * token)).load()
            k1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(2 * token + 1)).load()
            q0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(16 + 2 * token)).load()
            q1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(17 + 2 * token)).load()
            decay0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(32 + 2 * token)).load()
            decay1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(33 + 2 * token)).load()
            prefix0 = tla.mul(prefix0, decay0)
            prefix1 = tla.mul(prefix1, decay1)
            tla.tile_view(weighted_qk, tla.make_shape(64), tla.make_coord(2 * token)).store(tla.mul(prefix0, k0))
            tla.tile_view(weighted_qk, tla.make_shape(64), tla.make_coord(2 * token + 1)).store(tla.mul(prefix1, k1))
            tla.tile_view(weighted_qk, tla.make_shape(64), tla.make_coord(16 + 2 * token)).store(tla.mul(prefix0, q0))
            tla.tile_view(weighted_qk, tla.make_shape(64), tla.make_coord(17 + 2 * token)).store(tla.mul(prefix1, q1))
            diag0 = tla.mul(k0, q0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
            diag1 = tla.mul(k1, q1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
            tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(64 + token * 8 + token)).store(tla.add(diag0, diag1), params=_COEFF_SCALAR_STORE)
            ratio0 = tla.full(1.0, tla.Float32)
            ratio1 = tla.full(1.0, tla.Float32)
            for backward in tla.range(0, token, 1):
                previous = token - 1 - backward
                step0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(32 + 2 * (previous + 1))).load()
                step1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(33 + 2 * (previous + 1))).load()
                ratio0 = tla.mul(ratio0, step0)
                ratio1 = tla.mul(ratio1, step1)
                previous0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(2 * previous)).load()
                previous1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(2 * previous + 1)).load()
                adjusted0 = tla.mul(previous0, ratio0)
                adjusted1 = tla.mul(previous1, ratio1)
                ck0 = tla.mul(adjusted0, k0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
                ck1 = tla.mul(adjusted1, k1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
                cq0 = tla.mul(adjusted0, q0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
                cq1 = tla.mul(adjusted1, q1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
                tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(token * 8 + previous)).store(tla.add(ck0, ck1), params=_COEFF_SCALAR_STORE)
                tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(64 + token * 8 + previous)).store(tla.add(cq0, cq1), params=_COEFF_SCALAR_STORE)
    tla.pipe_barrier(tla.pipes.ALL)

@tla.jit
def convolve_packet_dma(merged, conv, head_weights, input_packet, history_packet, output_packet, conv_page, heads, head, page, begin, length, accepted):
    """Ordinary C-first depth-8 convolution, with all SIMT operands in UB."""
    feature = (head * 128).to(tla.Int64)
    base = page.to(tla.Int64) * conv_page + feature * tla.Int64(8)
    history_layout = tla.make_layout(tla.make_shape(3, 1024), tla.make_stride(1024, 1))
    local_history = tla.make_tensor(history_packet.ptr, history_layout)
    global_history = tla.make_tensor(conv.ptr + base, tla.make_layout(tla.make_shape(3, 1024), tla.make_stride(heads * 1024, 1)))
    tla.copy(local_history, global_history)
    packet_layout = tla.make_layout(tla.make_shape(length, 128), tla.make_stride(128, 1))
    for copy_component in tla.range(0, 3, 1):
        source = tla.make_tensor(merged.ptr + begin.to(tla.Int64) * tla.Int64(merged.origin_shape[1]) + feature + (copy_component * heads * 128).to(tla.Int64), tla.make_layout(tla.make_shape(length, 128), tla.make_stride(merged.origin_shape[1], 1)))
        target = tla.make_tensor(input_packet.ptr + copy_component * 1024, packet_layout)
        tla.copy(target, source)
    tla.pipe_barrier(tla.pipes.ALL)
    inputs = tla.make_tensor(input_packet.ptr, tla.make_layout(tla.make_shape(3, 1024), tla.make_stride(1024, 1)))
    outputs = tla.make_tensor(output_packet.ptr, tla.make_layout(tla.make_shape(3, 1024), tla.make_stride(1024, 1)))
    offset = tla.Int32(0)
    if accepted > 0:
        offset = accepted - 1
    with tla.vec.func(mode='simt', thread_block_dim=512):
        (worker, _, _) = tla.arch.thread_idx()
        if worker < 384:
            component = worker // 128
            lane = worker % 128
            prev0 = local_history[component, lane * 8 + offset]
            prev1 = local_history[component, lane * 8 + offset + 1]
            prev2 = local_history[component, lane * 8 + offset + 2]
            local_history[component, lane * 8] = prev1
            local_history[component, lane * 8 + 1] = prev2
            c0 = head_weights[component, lane * 4]
            c1 = head_weights[component, lane * 4 + 1]
            c2 = head_weights[component, lane * 4 + 2]
            c3 = head_weights[component, lane * 4 + 3]
            for t in tla.range(0, length, 1):
                x = inputs[component, t * 128 + lane]
                z = prev0.to(tla.Float32) * c0 + prev1.to(tla.Float32) * c1 + prev2.to(tla.Float32) * c2 + x.to(tla.Float32) * c3
                result = (z / (1.0 + tla.exp(-z))).to(tla.BFloat16)
                outputs[component, t * 128 + lane] = result
                local_history[component, lane * 8 + t + 2] = x
                prev0 = prev1
                prev1 = prev2
                prev2 = x
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(global_history, local_history)
    tla.pipe_barrier(tla.pipes.ALL)

@tla.jit
def prepare_verify_tokens_packet_simd(queries, keys_in, decay_logits, gate_logits, beta_logits, dt_vec, staged, previous_keys, sums, length, a, lower, cache_mode):
    """UB packet inputs; two 64-FP32 halves per token, without SIMT barriers."""
    flat_layout = tla.make_layout(tla.make_shape(1024), tla.make_stride(1))
    local_q = tla.make_tensor(queries.ptr, flat_layout)
    local_k = tla.make_tensor(keys_in.ptr, flat_layout)
    local_decay = tla.make_tensor(decay_logits.ptr, flat_layout)
    local_gate = tla.make_tensor(gate_logits.ptr, flat_layout)
    local_beta = tla.make_tensor(beta_logits.ptr, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
    with tla.vec.func(mode='simd'):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        zero = tla.full(0.0, tla.Float32)
        one = tla.full(1.0, tla.Float32)
        first = tla.full(0, tla.Int32)
        lower_vec = tla.full(lower, tla.Float32)
        neg_exp_a = tla.sub(zero, tla.exp(tla.full(a, tla.Float32)))
        dt0 = tla.tile_view(dt_vec, tla.make_shape(64), tla.make_coord(0)).load()
        dt1 = tla.tile_view(dt_vec, tla.make_shape(64), tla.make_coord(1)).load()
        tla.tile_view(previous_keys, tla.make_shape(64), tla.make_coord(0)).store(zero)
        tla.tile_view(previous_keys, tla.make_shape(64), tla.make_coord(1)).store(zero)
        for token in tla.range(0, length, 1):
            k0 = tla.tile_view(local_k, tla.make_shape(64), tla.make_coord(2 * token)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            k1 = tla.tile_view(local_k, tla.make_shape(64), tla.make_coord(2 * token + 1)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            q0 = tla.tile_view(local_q, tla.make_shape(64), tla.make_coord(2 * token)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            q1 = tla.tile_view(local_q, tla.make_shape(64), tla.make_coord(2 * token + 1)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            kn0 = tla.mul(k0, k0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
            kn1 = tla.mul(k1, k1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
            qn0 = tla.mul(q0, q0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
            qn1 = tla.mul(q1, q1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
            ks = tla.mul(one, tla.gather(tla.add(kn0, kn1), first))
            qs = tla.mul(one, tla.gather(tla.add(qn0, qn1), first))
            if cache_mode == 0:
                ks = tla.add(ks, tla.full(1e-06, tla.Float32))
                qs = tla.add(qs, tla.full(1e-06, tla.Float32))
            else:
                ks = tla.where(tla.cmp(ks, 0.0, mode='le'), one, ks)
                qs = tla.where(tla.cmp(qs, 0.0, mode='le'), one, qs)
            invk = tla.div(one, tla.sqrt(ks))
            invq = tla.div(tla.full(0.08838834764831845, tla.Float32), tla.sqrt(qs))
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(2 * token)).store(tla.mul(k0, invk))
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(2 * token + 1)).store(tla.mul(k1, invk))
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(16 + 2 * token)).store(tla.mul(q0, invq))
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(17 + 2 * token)).store(tla.mul(q1, invq))
            tla.tile_view(sums, tla.make_shape(1), tla.make_coord(128 + token)).store(invk, _COEFF_SCALAR_STORE)
            tla.tile_view(sums, tla.make_shape(1), tla.make_coord(136 + token)).store(invq, _COEFF_SCALAR_STORE)
            raw0 = tla.tile_view(local_decay, tla.make_shape(64), tla.make_coord(2 * token)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            raw1 = tla.tile_view(local_decay, tla.make_shape(64), tla.make_coord(2 * token + 1)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            d0 = tla.exp(tla.div(lower_vec, tla.add(one, tla.exp(tla.mul(neg_exp_a, tla.add(raw0, dt0))))))
            d1 = tla.exp(tla.div(lower_vec, tla.add(one, tla.exp(tla.mul(neg_exp_a, tla.add(raw1, dt1))))))
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(32 + 2 * token)).store(d0)
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(33 + 2 * token)).store(d1)
            gate0 = tla.tile_view(local_gate, tla.make_shape(64), tla.make_coord(2 * token)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            gate1 = tla.tile_view(local_gate, tla.make_shape(64), tla.make_coord(2 * token + 1)).load(_P_BF16_LOAD).to(tla.Float32, _P_UPCAST)
            denom0 = tla.add(one, tla.exp(tla.sub(zero, gate0)))
            denom1 = tla.add(one, tla.exp(tla.sub(zero, gate1)))
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(48 + 2 * token)).store(denom0)
            tla.tile_view(staged, tla.make_shape(64), tla.make_coord(49 + 2 * token)).store(denom1)
            beta = tla.tile_view(local_beta, tla.make_shape(1), tla.make_coord(16 * token)).load(_P_BETA_LOAD).to(tla.Float32, _P_UPCAST)
            beta_denom = tla.add(one, tla.exp(tla.sub(zero, beta)))
            tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4096 + token)).store(beta_denom, _COEFF_SCALAR_STORE)
    tla.pipe_barrier(tla.pipes.ALL)

@tla.jit
def project_lowrank_resident(x: tla.Tensor, weight_t: tla.Tensor, out: tla.Tensor, column, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free):
    weights_gm = tla.tile_view(weight_t, tla.make_shape(128, 512), tla.make_coord(0, column))
    weights_l1 = tla.make_tensor_like(b1, weights_gm)
    tla.copy(weights_l1, weights_gm)
    tla.set_flag(l1_even)
    tla.set_flag(l1_odd)
    tla.set_flag(l0_even)
    tla.set_flag(l0_odd)
    tla.set_flag(acc_free)
    for row in tla.range(0, (x.origin_shape[0] + 63) // 64, 1):
        slot = row % 2
        if slot == 0:
            tla.wait_flag(l1_even)
        else:
            tla.wait_flag(l1_odd)
        activation_gm = tla.tile_view(x, tla.make_shape(64, 128), tla.make_coord(row, 0))
        activation_l1 = tla.make_tensor_like(a1 + slot * 8192, activation_gm)
        tla.copy(activation_l1, activation_gm)
        tla.set_flag(l1_ready)
        tla.wait_flag(l1_ready)
        destination = tla.tile_view(out, tla.make_shape(64, 512), tla.make_coord(row, column))
        accumulation = tla.make_tensor_like(c0, destination)
        tla.wait_flag(acc_free)
        for sub in tla.range(0, 4, 1):
            depth = sub % 2
            if depth == 0:
                tla.wait_flag(l0_even)
            else:
                tla.wait_flag(l0_odd)
            aa = tla.tile_view(activation_l1, tla.make_shape(64, 32), tla.make_coord(0, sub))
            bb = tla.tile_view(weights_l1, tla.make_shape(32, 512), tla.make_coord(sub, 0))
            ma = tla.make_tensor_like(a0 + depth * 2048, aa)
            mb = tla.make_tensor_like(b0 + depth * 16384, bb)
            tla.copy(ma, aa)
            tla.copy(mb, bb)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad(accumulation, ma, mb, init_c=sub == 0)
            if depth == 0:
                tla.set_flag(l0_even)
            else:
                tla.set_flag(l0_odd)
        if slot == 0:
            tla.set_flag(l1_even)
        else:
            tla.set_flag(l1_odd)
        tla.set_flag(acc_ready)
        tla.wait_flag(acc_ready)
        tla.copy(destination, accumulation)
        tla.set_flag(acc_free)
    tla.wait_flag(l1_even)
    tla.wait_flag(l1_odd)
    tla.wait_flag(l0_even)
    tla.wait_flag(l0_odd)
    tla.wait_flag(acc_free)

@tla.jit
def solve_finish_packet_fused(values, u, staged, base_kq, coefficients, gated, kg, decay_cache, normalized_key_cache, keys_in, decay_logits, norm, packet_shape, gating_layout, current, feature, length, row, heads, h, capacity, kg_pitch, cache_mode, store_raw_gate, eps, u_base):
    """Keep the BF16 core boundary, then reduce both halves of each token."""
    save_base = u_base
    if row < 0:
        save_base = tla.Int64(0)
    corrections = tla.make_tensor(u.ptr + save_base, tla.make_layout(packet_shape, tla.make_stride(128, 1)))
    update_ptr = tla.allocate(1024, tla.Float32, tla.AddressSpace.ub, 256)
    updates = tla.make_tensor(update_ptr, tla.make_layout(packet_shape, tla.make_stride(128, 1)))
    value_flat = tla.make_tensor(values.ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    update_flat = tla.make_tensor(update_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    out_seq = tla.make_tensor(gated.ptr + current + feature, gating_layout)
    chk_row = row
    if chk_row < 0:
        chk_row = tla.Int32(0)
    cache_ptr = (chk_row.to(tla.Int64) * heads.to(tla.Int64) + h.to(tla.Int64)) * capacity.to(tla.Int64) * tla.Int64(128)
    key_ptr = chk_row.to(tla.Int64) * kg_pitch + (h * capacity * 256).to(tla.Int64)
    record_layout = tla.make_layout(packet_shape, tla.make_stride(256, 1))
    cache_layout = tla.make_layout(packet_shape, tla.make_stride(128, 1))
    raw_key_record = tla.make_tensor(kg.ptr + key_ptr, record_layout)
    raw_gate_record = tla.make_tensor(kg.ptr + key_ptr + tla.Int64(128), record_layout)
    decay_record = tla.make_tensor(decay_cache.ptr + cache_ptr, cache_layout)
    key_norm_record = tla.make_tensor(normalized_key_cache.ptr + cache_ptr, cache_layout)
    packet_ptr = tla.allocate(3072, tla.BFloat16, tla.AddressSpace.ub, 256)
    output_layout = tla.make_layout(packet_shape, tla.make_stride(128, 1))
    local_gated = tla.make_tensor(packet_ptr, output_layout)
    local_decay = tla.make_tensor(packet_ptr + 1024, output_layout)
    local_norm_key = tla.make_tensor(packet_ptr + 2048, output_layout)
    local_gamma = norm
    gated_flat = tla.make_tensor(packet_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    decay_flat = tla.make_tensor(packet_ptr + 1024, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    key_flat = tla.make_tensor(packet_ptr + 2048, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
    tla.pipe_barrier(tla.pipes.ALL)
    tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
    with tla.vec.func(mode='simd'):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        first = tla.full(0, tla.Int32)
        gamma0 = tla.tile_view(local_gamma, tla.make_shape(64), tla.make_coord(0)).load()
        gamma1 = tla.tile_view(local_gamma, tla.make_shape(64), tla.make_coord(1)).load()
        pred0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(0)).load()
        read0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(16)).load()
        pred1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(1)).load()
        read1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(17)).load()
        den = tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4096)).load(_K_SCALAR)
        diag = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(64)).load(_K_SCALAR)
        val0 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(0)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u0_0 = tla.div(tla.sub(val0, pred0), den)
        y0 = tla.add(read0, tla.mul(u0_0, diag))
        y0 = y0.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(0)).store(u0_0)
        val1 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(1)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u0_1 = tla.div(tla.sub(val1, pred1), den)
        y1 = tla.add(read1, tla.mul(u0_1, diag))
        y1 = y1.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(1)).store(u0_1)
        sq0 = tla.mul(y0, y0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        sq1 = tla.mul(y1, y1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        total = tla.gather(tla.add(sq0, sq1), first)
        inv = tla.div(tla.full(1.0, tla.Float32), tla.sqrt(tla.add(tla.mul(total, tla.full(0.0078125, tla.Float32)), tla.full(eps, tla.Float32))))
        den0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(48)).load()
        den1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(49)).load()
        o0 = tla.div(tla.mul(tla.mul(y0, inv), gamma0), den0)
        o1 = tla.div(tla.mul(tla.mul(y1, inv), gamma1), den1)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(0)).store(o0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(1)).store(o1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        if row >= 0:
            if cache_mode > 0:
                d_0_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(32)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(0)).store(d_0_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                d_0_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(33)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(1)).store(d_0_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
            if cache_mode == 2:
                k_0_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(0)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(0)).store(k_0_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                k_0_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(1)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(1)).store(k_0_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        pred0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(2)).load()
        read0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(18)).load()
        pred1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(3)).load()
        read1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(19)).load()
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(8)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(72)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u0_0, ck))
        read0 = tla.add(read0, tla.mul(u0_0, cq))
        pred1 = tla.add(pred1, tla.mul(u0_1, ck))
        read1 = tla.add(read1, tla.mul(u0_1, cq))
        den = tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4097)).load(_K_SCALAR)
        diag = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(73)).load(_K_SCALAR)
        val0 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(2)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u1_0 = tla.div(tla.sub(val0, pred0), den)
        y0 = tla.add(read0, tla.mul(u1_0, diag))
        y0 = y0.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(2)).store(u1_0)
        val1 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(3)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u1_1 = tla.div(tla.sub(val1, pred1), den)
        y1 = tla.add(read1, tla.mul(u1_1, diag))
        y1 = y1.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(3)).store(u1_1)
        sq0 = tla.mul(y0, y0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        sq1 = tla.mul(y1, y1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        total = tla.gather(tla.add(sq0, sq1), first)
        inv = tla.div(tla.full(1.0, tla.Float32), tla.sqrt(tla.add(tla.mul(total, tla.full(0.0078125, tla.Float32)), tla.full(eps, tla.Float32))))
        den0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(50)).load()
        den1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(51)).load()
        o0 = tla.div(tla.mul(tla.mul(y0, inv), gamma0), den0)
        o1 = tla.div(tla.mul(tla.mul(y1, inv), gamma1), den1)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(2)).store(o0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(3)).store(o1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        if row >= 0:
            if cache_mode > 0:
                d_1_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(34)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(2)).store(d_1_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                d_1_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(35)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(3)).store(d_1_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
            if cache_mode == 2:
                k_1_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(2)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(2)).store(k_1_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                k_1_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(3)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(3)).store(k_1_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        pred0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(4)).load()
        read0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(20)).load()
        pred1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(5)).load()
        read1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(21)).load()
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(16)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(80)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u0_0, ck))
        read0 = tla.add(read0, tla.mul(u0_0, cq))
        pred1 = tla.add(pred1, tla.mul(u0_1, ck))
        read1 = tla.add(read1, tla.mul(u0_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(17)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(81)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u1_0, ck))
        read0 = tla.add(read0, tla.mul(u1_0, cq))
        pred1 = tla.add(pred1, tla.mul(u1_1, ck))
        read1 = tla.add(read1, tla.mul(u1_1, cq))
        den = tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4098)).load(_K_SCALAR)
        diag = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(82)).load(_K_SCALAR)
        val0 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(4)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u2_0 = tla.div(tla.sub(val0, pred0), den)
        y0 = tla.add(read0, tla.mul(u2_0, diag))
        y0 = y0.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(4)).store(u2_0)
        val1 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(5)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u2_1 = tla.div(tla.sub(val1, pred1), den)
        y1 = tla.add(read1, tla.mul(u2_1, diag))
        y1 = y1.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(5)).store(u2_1)
        sq0 = tla.mul(y0, y0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        sq1 = tla.mul(y1, y1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        total = tla.gather(tla.add(sq0, sq1), first)
        inv = tla.div(tla.full(1.0, tla.Float32), tla.sqrt(tla.add(tla.mul(total, tla.full(0.0078125, tla.Float32)), tla.full(eps, tla.Float32))))
        den0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(52)).load()
        den1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(53)).load()
        o0 = tla.div(tla.mul(tla.mul(y0, inv), gamma0), den0)
        o1 = tla.div(tla.mul(tla.mul(y1, inv), gamma1), den1)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(4)).store(o0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(5)).store(o1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        if row >= 0:
            if cache_mode > 0:
                d_2_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(36)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(4)).store(d_2_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                d_2_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(37)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(5)).store(d_2_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
            if cache_mode == 2:
                k_2_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(4)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(4)).store(k_2_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                k_2_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(5)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(5)).store(k_2_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        pred0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(6)).load()
        read0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(22)).load()
        pred1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(7)).load()
        read1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(23)).load()
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(24)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(88)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u0_0, ck))
        read0 = tla.add(read0, tla.mul(u0_0, cq))
        pred1 = tla.add(pred1, tla.mul(u0_1, ck))
        read1 = tla.add(read1, tla.mul(u0_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(25)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(89)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u1_0, ck))
        read0 = tla.add(read0, tla.mul(u1_0, cq))
        pred1 = tla.add(pred1, tla.mul(u1_1, ck))
        read1 = tla.add(read1, tla.mul(u1_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(26)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(90)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u2_0, ck))
        read0 = tla.add(read0, tla.mul(u2_0, cq))
        pred1 = tla.add(pred1, tla.mul(u2_1, ck))
        read1 = tla.add(read1, tla.mul(u2_1, cq))
        den = tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4099)).load(_K_SCALAR)
        diag = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(91)).load(_K_SCALAR)
        val0 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(6)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u3_0 = tla.div(tla.sub(val0, pred0), den)
        y0 = tla.add(read0, tla.mul(u3_0, diag))
        y0 = y0.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(6)).store(u3_0)
        val1 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(7)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u3_1 = tla.div(tla.sub(val1, pred1), den)
        y1 = tla.add(read1, tla.mul(u3_1, diag))
        y1 = y1.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(7)).store(u3_1)
        sq0 = tla.mul(y0, y0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        sq1 = tla.mul(y1, y1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        total = tla.gather(tla.add(sq0, sq1), first)
        inv = tla.div(tla.full(1.0, tla.Float32), tla.sqrt(tla.add(tla.mul(total, tla.full(0.0078125, tla.Float32)), tla.full(eps, tla.Float32))))
        den0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(54)).load()
        den1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(55)).load()
        o0 = tla.div(tla.mul(tla.mul(y0, inv), gamma0), den0)
        o1 = tla.div(tla.mul(tla.mul(y1, inv), gamma1), den1)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(6)).store(o0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(7)).store(o1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        if row >= 0:
            if cache_mode > 0:
                d_3_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(38)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(6)).store(d_3_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                d_3_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(39)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(7)).store(d_3_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
            if cache_mode == 2:
                k_3_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(6)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(6)).store(k_3_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                k_3_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(7)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(7)).store(k_3_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        pred0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(8)).load()
        read0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(24)).load()
        pred1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(9)).load()
        read1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(25)).load()
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(32)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(96)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u0_0, ck))
        read0 = tla.add(read0, tla.mul(u0_0, cq))
        pred1 = tla.add(pred1, tla.mul(u0_1, ck))
        read1 = tla.add(read1, tla.mul(u0_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(33)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(97)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u1_0, ck))
        read0 = tla.add(read0, tla.mul(u1_0, cq))
        pred1 = tla.add(pred1, tla.mul(u1_1, ck))
        read1 = tla.add(read1, tla.mul(u1_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(34)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(98)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u2_0, ck))
        read0 = tla.add(read0, tla.mul(u2_0, cq))
        pred1 = tla.add(pred1, tla.mul(u2_1, ck))
        read1 = tla.add(read1, tla.mul(u2_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(35)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(99)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u3_0, ck))
        read0 = tla.add(read0, tla.mul(u3_0, cq))
        pred1 = tla.add(pred1, tla.mul(u3_1, ck))
        read1 = tla.add(read1, tla.mul(u3_1, cq))
        den = tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4100)).load(_K_SCALAR)
        diag = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(100)).load(_K_SCALAR)
        val0 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(8)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u4_0 = tla.div(tla.sub(val0, pred0), den)
        y0 = tla.add(read0, tla.mul(u4_0, diag))
        y0 = y0.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(8)).store(u4_0)
        val1 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(9)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u4_1 = tla.div(tla.sub(val1, pred1), den)
        y1 = tla.add(read1, tla.mul(u4_1, diag))
        y1 = y1.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(9)).store(u4_1)
        sq0 = tla.mul(y0, y0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        sq1 = tla.mul(y1, y1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        total = tla.gather(tla.add(sq0, sq1), first)
        inv = tla.div(tla.full(1.0, tla.Float32), tla.sqrt(tla.add(tla.mul(total, tla.full(0.0078125, tla.Float32)), tla.full(eps, tla.Float32))))
        den0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(56)).load()
        den1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(57)).load()
        o0 = tla.div(tla.mul(tla.mul(y0, inv), gamma0), den0)
        o1 = tla.div(tla.mul(tla.mul(y1, inv), gamma1), den1)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(8)).store(o0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(9)).store(o1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        if row >= 0:
            if cache_mode > 0:
                d_4_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(40)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(8)).store(d_4_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                d_4_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(41)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(9)).store(d_4_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
            if cache_mode == 2:
                k_4_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(8)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(8)).store(k_4_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                k_4_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(9)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(9)).store(k_4_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        pred0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(10)).load()
        read0 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(26)).load()
        pred1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(11)).load()
        read1 = tla.tile_view(base_kq, tla.make_shape(64), tla.make_coord(27)).load()
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(40)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(104)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u0_0, ck))
        read0 = tla.add(read0, tla.mul(u0_0, cq))
        pred1 = tla.add(pred1, tla.mul(u0_1, ck))
        read1 = tla.add(read1, tla.mul(u0_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(41)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(105)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u1_0, ck))
        read0 = tla.add(read0, tla.mul(u1_0, cq))
        pred1 = tla.add(pred1, tla.mul(u1_1, ck))
        read1 = tla.add(read1, tla.mul(u1_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(42)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(106)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u2_0, ck))
        read0 = tla.add(read0, tla.mul(u2_0, cq))
        pred1 = tla.add(pred1, tla.mul(u2_1, ck))
        read1 = tla.add(read1, tla.mul(u2_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(43)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(107)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u3_0, ck))
        read0 = tla.add(read0, tla.mul(u3_0, cq))
        pred1 = tla.add(pred1, tla.mul(u3_1, ck))
        read1 = tla.add(read1, tla.mul(u3_1, cq))
        ck = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(44)).load(_K_SCALAR)
        cq = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(108)).load(_K_SCALAR)
        pred0 = tla.add(pred0, tla.mul(u4_0, ck))
        read0 = tla.add(read0, tla.mul(u4_0, cq))
        pred1 = tla.add(pred1, tla.mul(u4_1, ck))
        read1 = tla.add(read1, tla.mul(u4_1, cq))
        den = tla.tile_view(staged, tla.make_shape(1), tla.make_coord(4101)).load(_K_SCALAR)
        diag = tla.tile_view(coefficients, tla.make_shape(1), tla.make_coord(109)).load(_K_SCALAR)
        val0 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(10)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u5_0 = tla.div(tla.sub(val0, pred0), den)
        y0 = tla.add(read0, tla.mul(u5_0, diag))
        y0 = y0.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(10)).store(u5_0)
        val1 = tla.tile_view(value_flat, tla.make_shape(64), tla.make_coord(11)).load(_V_BF16_LOAD).to(tla.Float32, _V_UPCAST)
        u5_1 = tla.div(tla.sub(val1, pred1), den)
        y1 = tla.add(read1, tla.mul(u5_1, diag))
        y1 = y1.to(tla.BFloat16, _V_DOWNCAST).to(tla.Float32, _V_UPCAST)
        tla.tile_view(update_flat, tla.make_shape(64), tla.make_coord(11)).store(u5_1)
        sq0 = tla.mul(y0, y0).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        sq1 = tla.mul(y1, y1).reduce(tla.ReductionOp.ADD, mode=tla.ReduceMode.INTER_BLOCK, mask=mask)
        total = tla.gather(tla.add(sq0, sq1), first)
        inv = tla.div(tla.full(1.0, tla.Float32), tla.sqrt(tla.add(tla.mul(total, tla.full(0.0078125, tla.Float32)), tla.full(eps, tla.Float32))))
        den0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(58)).load()
        den1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(59)).load()
        o0 = tla.div(tla.mul(tla.mul(y0, inv), gamma0), den0)
        o1 = tla.div(tla.mul(tla.mul(y1, inv), gamma1), den1)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(10)).store(o0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        tla.tile_view(gated_flat, tla.make_shape(64), tla.make_coord(11)).store(o1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
        if row >= 0:
            if cache_mode > 0:
                d_5_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(42)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(10)).store(d_5_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                d_5_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(43)).load()
                tla.tile_view(decay_flat, tla.make_shape(64), tla.make_coord(11)).store(d_5_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
            if cache_mode == 2:
                k_5_0 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(10)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(10)).store(k_5_0.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
                k_5_1 = tla.tile_view(staged, tla.make_shape(64), tla.make_coord(11)).load()
                tla.tile_view(key_flat, tla.make_shape(64), tla.make_coord(11)).store(k_5_1.to(tla.BFloat16, _V_DOWNCAST), _V_BF16_STORE)
    tla.pipe_barrier(tla.pipes.ALL)
    if row >= 0:
        tla.copy(corrections, updates)
    tla.copy(out_seq, local_gated)
    if row >= 0:
        tla.copy(raw_key_record, keys_in)
        if store_raw_gate != 0:
            tla.copy(raw_gate_record, decay_logits)
        if cache_mode > 0:
            tla.copy(decay_record, local_decay)
        if cache_mode == 2:
            tla.copy(key_norm_record, local_norm_key)
    tla.pipe_barrier(tla.pipes.ALL)

@tla.jit
def project_lowrank_resident_rows(x: tla.Tensor, weight_t: tla.Tensor, out: tla.Tensor, column, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, tile_rows: tla.Constexpr=64):
    weights_gm = tla.tile_view(weight_t, tla.make_shape(128, 512), tla.make_coord(0, column))
    weights_l1 = tla.make_tensor_like(b1, weights_gm)
    tla.copy(weights_l1, weights_gm)
    tla.set_flag(l1_even)
    tla.set_flag(l1_odd)
    tla.set_flag(l0_even)
    tla.set_flag(l0_odd)
    tla.set_flag(acc_free)
    for row in tla.range(0, (x.origin_shape[0] + tile_rows - 1) // tile_rows, 1):
        slot = row % 2
        if slot == 0:
            tla.wait_flag(l1_even)
        else:
            tla.wait_flag(l1_odd)
        activation_gm = tla.tile_view(x, tla.make_shape(tile_rows, 128), tla.make_coord(row, 0))
        activation_l1 = tla.make_tensor_like(a1 + slot * (tile_rows * 128), activation_gm)
        tla.copy(activation_l1, activation_gm)
        tla.set_flag(l1_ready)
        tla.wait_flag(l1_ready)
        destination = tla.tile_view(out, tla.make_shape(tile_rows, 512), tla.make_coord(row, column))
        accumulation = tla.make_tensor_like(c0, destination)
        tla.wait_flag(acc_free)
        for sub in tla.range(0, 4, 1):
            depth = sub % 2
            if depth == 0:
                tla.wait_flag(l0_even)
            else:
                tla.wait_flag(l0_odd)
            aa = tla.tile_view(activation_l1, tla.make_shape(tile_rows, 32), tla.make_coord(0, sub))
            bb = tla.tile_view(weights_l1, tla.make_shape(32, 512), tla.make_coord(sub, 0))
            ma = tla.make_tensor_like(a0 + depth * (tile_rows * 32), aa)
            mb = tla.make_tensor_like(b0 + depth * 16384, bb)
            tla.copy(ma, aa)
            tla.copy(mb, bb)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad(accumulation, ma, mb, init_c=sub == 0)
            if depth == 0:
                tla.set_flag(l0_even)
            else:
                tla.set_flag(l0_odd)
        if slot == 0:
            tla.set_flag(l1_even)
        else:
            tla.set_flag(l1_odd)
        tla.set_flag(acc_ready)
        tla.wait_flag(acc_ready)
        tla.copy(destination, accumulation)
        tla.set_flag(acc_free)
    tla.wait_flag(l1_even)
    tla.wait_flag(l1_odd)
    tla.wait_flag(l0_even)
    tla.wait_flag(l0_odd)
    tla.wait_flag(acc_free)

@tla.jit
def project_input_pipelined(x: tla.Tensor, weight_t: tla.Tensor, out: tla.Tensor, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l0_ready, acc_ready, acc_free, tile_rows: tla.Constexpr=304, tile_k: tla.Constexpr=128, sub_k: tla.Constexpr=32, tile_cols: tla.Constexpr=208):
    """Wi only: issue the next K-panel transfer before consuming current L0 tiles."""
    ready_even = tla.flag('wi_even_ready', tla.arch.MTE2, tla.arch.MTE1)
    ready_odd = tla.flag('wi_odd_ready', tla.arch.MTE2, tla.arch.MTE1)
    (m, k) = x.origin_shape
    cols = (out.origin_shape[1] + tile_cols - 1) // tile_cols
    token_tiles = (m + tile_rows - 1) // tile_rows
    panels = (k + tile_k - 1) // tile_k
    tla.set_flag(l1_even)
    tla.set_flag(l1_odd)
    tla.set_flag(l0_even)
    tla.set_flag(l0_odd)
    tla.set_flag(acc_free)
    for tile in tla.range(tla.arch.block_idx(), token_tiles * cols, tla.arch.block_num()):
        r = tile % token_tiles
        c = tile // token_tiles
        dst = tla.tile_view(out, tla.make_shape(tile_rows, tile_cols), tla.make_coord(r, c))
        acc = tla.make_tensor_like(c0, dst)
        first_a = tla.tile_view(x, tla.make_shape(tile_rows, tile_k), tla.make_coord(r, 0))
        first_b = tla.tile_view(weight_t, tla.make_shape(tile_k, tile_cols), tla.make_coord(0, c))
        first_la = tla.make_tensor_like(a1, first_a)
        first_lb = tla.make_tensor_like(b1, first_b)
        tla.wait_flag(l1_even)
        tla.copy(first_la, first_a)
        tla.copy(first_lb, first_b, cache_policy=tla.params.CachePolicy.DISABLE)
        tla.set_flag(ready_even)
        for j in tla.range(0, panels, 1):
            slot = j % 2
            if slot == 0:
                tla.wait_flag(ready_even)
            else:
                tla.wait_flag(ready_odd)
            if j + 1 < panels:
                next_a = tla.tile_view(x, tla.make_shape(tile_rows, tile_k), tla.make_coord(r, j + 1))
                next_b = tla.tile_view(weight_t, tla.make_shape(tile_k, tile_cols), tla.make_coord(j + 1, c))
                next_slot = (j + 1) % 2
                next_la = tla.make_tensor_like(a1 + next_slot * (tile_rows * tile_k), next_a)
                next_lb = tla.make_tensor_like(b1 + next_slot * (tile_k * tile_cols), next_b)
                if next_slot == 0:
                    tla.wait_flag(l1_even)
                else:
                    tla.wait_flag(l1_odd)
                tla.copy(next_la, next_a)
                tla.copy(next_lb, next_b, cache_policy=tla.params.CachePolicy.DISABLE)
                if next_slot == 0:
                    tla.set_flag(ready_even)
                else:
                    tla.set_flag(ready_odd)
            current_a = tla.tile_view(x, tla.make_shape(tile_rows, tile_k), tla.make_coord(r, j))
            current_b = tla.tile_view(weight_t, tla.make_shape(tile_k, tile_cols), tla.make_coord(j, c))
            la = tla.make_tensor_like(a1 + slot * (tile_rows * tile_k), current_a)
            lb = tla.make_tensor_like(b1 + slot * (tile_k * tile_cols), current_b)
            remaining = k - j * tile_k
            if remaining > tile_k:
                remaining = tla.Int32(tile_k)
            for sub in tla.range(0, (remaining + sub_k - 1) // sub_k, 1):
                ap = tla.tile_view(la, tla.make_shape(tile_rows, sub_k), tla.make_coord(0, sub))
                bp = tla.tile_view(lb, tla.make_shape(sub_k, tile_cols), tla.make_coord(sub, 0))
                depth = sub % 2
                if depth == 0:
                    tla.wait_flag(l0_even)
                else:
                    tla.wait_flag(l0_odd)
                ma = tla.make_tensor_like(a0 + depth * (tile_rows * sub_k), ap)
                mb = tla.make_tensor_like(b0 + depth * (sub_k * tile_cols), bp)
                tla.copy(ma, ap)
                tla.copy(mb, bp)
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                if j == 0 and sub == 0:
                    tla.wait_flag(acc_free)
                tla.mmad(acc, ma, mb, init_c=j == 0 and sub == 0)
                if depth == 0:
                    tla.set_flag(l0_even)
                else:
                    tla.set_flag(l0_odd)
            if slot == 0:
                tla.set_flag(l1_even)
            else:
                tla.set_flag(l1_odd)
        tla.set_flag(acc_ready)
        tla.wait_flag(acc_ready)
        tla.copy(dst, acc)
        tla.set_flag(acc_free)
    tla.wait_flag(l1_even)
    tla.wait_flag(l1_odd)
    tla.wait_flag(l0_even)
    tla.wait_flag(l0_odd)
    tla.wait_flag(acc_free)

@tla.jit
def project_wo_prefetch(x: tla.Tensor, weight_t: tla.Tensor, out: tla.Tensor, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, ready_even, ready_odd, l0_ready, acc_ready, acc_free, tile_rows: tla.Constexpr, sub_k: tla.Constexpr, tile_k: tla.Constexpr=256, stagger: tla.Constexpr=False):
    (m, k) = x.origin_shape
    tile_cols = 128
    row_tiles = (m + tile_rows - 1) // tile_rows
    column_tiles = (out.origin_shape[1] + tile_cols - 1) // tile_cols
    panel_end = (k + tile_k - 1) // tile_k
    if tla.const_expr(stagger):
        panel_phase = (tla.arch.block_idx() // 4) * (1024 // tile_k)
    tla.set_flag(l1_even)
    tla.set_flag(l1_odd)
    tla.set_flag(l0_even)
    tla.set_flag(l0_odd)
    tla.set_flag(acc_free)
    for tile in tla.range(tla.arch.block_idx(), row_tiles * column_tiles, tla.arch.block_num()):
        r = tile % row_tiles
        c = tile // row_tiles
        dst = tla.tile_view(out, tla.make_shape(tile_rows, tile_cols), tla.make_coord(r, c))
        acc = tla.make_tensor_like(c0, dst)
        for step in tla.range(0, panel_end + 1, 1):
            if step < panel_end:
                producer_slot = step % 2
                if producer_slot == 0:
                    tla.wait_flag(l1_even)
                else:
                    tla.wait_flag(l1_odd)
                write_panel = step
                if tla.const_expr(stagger):
                    write_panel = (step + panel_phase) % panel_end
                next_a = tla.tile_view(x, tla.make_shape(tile_rows, tile_k), tla.make_coord(r, write_panel))
                next_b = tla.tile_view(weight_t, tla.make_shape(tile_k, tile_cols), tla.make_coord(write_panel, c))
                next_la = tla.make_tensor_like(a1 + producer_slot * (tile_rows * tile_k), next_a)
                next_lb = tla.make_tensor_like(b1 + producer_slot * (tile_k * tile_cols), next_b)
                if tile != tla.arch.block_idx() or step >= 2:
                    load_weight_panel(next_lb, next_b, c, False, (write_panel + 1) * tile_k <= k and (c + 1) * tile_cols <= weight_t.origin_shape[1], write_panel)
                tla.copy(next_la, next_a)
                if producer_slot == 0:
                    tla.set_flag(ready_even)
                else:
                    tla.set_flag(ready_odd)
            if step > 0:
                j = step - 1
                slot = j % 2
                if slot == 0:
                    tla.wait_flag(ready_even)
                else:
                    tla.wait_flag(ready_odd)
                read_panel = j
                if tla.const_expr(stagger):
                    read_panel = (j + panel_phase) % panel_end
                a = tla.tile_view(x, tla.make_shape(tile_rows, tile_k), tla.make_coord(r, read_panel))
                b = tla.tile_view(weight_t, tla.make_shape(tile_k, tile_cols), tla.make_coord(read_panel, c))
                la = tla.make_tensor_like(a1 + slot * (tile_rows * tile_k), a)
                lb = tla.make_tensor_like(b1 + slot * (tile_k * tile_cols), b)
                remaining = k - read_panel * tile_k
                if remaining > tile_k:
                    remaining = tla.Int32(tile_k)
                for sub in tla.range(0, (remaining + (sub_k - 1)) // sub_k, 1):
                    ap = tla.tile_view(la, tla.make_shape(tile_rows, sub_k), tla.make_coord(0, sub))
                    bp = tla.tile_view(lb, tla.make_shape(sub_k, tile_cols), tla.make_coord(sub, 0))
                    depth = sub % 2
                    if depth == 0:
                        tla.wait_flag(l0_even)
                    else:
                        tla.wait_flag(l0_odd)
                    ma = tla.make_tensor_like(a0 + depth * (tile_rows * sub_k), ap)
                    mb = tla.make_tensor_like(b0 + depth * (sub_k * tile_cols), bp)
                    tla.copy(ma, ap)
                    tla.copy(mb, bp)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    if j == 0 and sub == 0:
                        tla.wait_flag(acc_free)
                    tla.mmad(acc, ma, mb, init_c=j == 0 and sub == 0)
                    if depth == 0:
                        tla.set_flag(l0_even)
                    else:
                        tla.set_flag(l0_odd)
                if slot == 0:
                    tla.set_flag(l1_even)
                else:
                    tla.set_flag(l1_odd)
        tla.set_flag(acc_ready)
        tla.wait_flag(acc_ready)
        tla.copy(dst, acc)
        tla.set_flag(acc_free)
    tla.wait_flag(l1_even)
    tla.wait_flag(l1_odd)
    tla.wait_flag(l0_even)
    tla.wait_flag(l0_odd)
    tla.wait_flag(acc_free)

@tla.kernel
def glm_verify_checkpoint_shared_family(x: tla.Tensor, wi: tla.Tensor, wf: tla.Tensor, wg: tla.Tensor, wo: tla.Tensor, coeff: tla.Tensor, a_log: tla.Tensor, bias: tla.Tensor, gamma: tla.Tensor, conv: tla.Tensor, state: tla.Tensor, u: tla.Tensor, kg: tla.Tensor, decay_cache: tla.Tensor, normalized_key_cache: tla.Tensor, starts: tla.Tensor, pages: tla.Tensor, counts: tla.Tensor, rows: tla.Tensor, pending: tla.Tensor, out: tla.Tensor, merged: tla.Tensor, fa: tla.Tensor, ga: tla.Tensor, raw: tla.Tensor, gate: tla.Tensor, filtered: tla.Tensor, gated: tla.Tensor, conv_page: tla.Int64, conv_channel: tla.Int64, conv_time: tla.Int64, state_pitch: tla.Int64, u_pitch: tla.Int64, kg_pitch: tla.Int64, index_stride: int, heads: tla.Constexpr, capacity: tla.Constexpr, batch: tla.Constexpr, deferred: tla.Constexpr, mapped: tla.Constexpr, cache_mode: tla.Constexpr, store_raw_gate: tla.Constexpr, lower: float, eps: float, single_pass: tla.Constexpr, short_weights: tla.Constexpr=False, overlap_heads: tla.Constexpr=False, batch_weight_order: tla.Constexpr=False, projection_rows: tla.Constexpr=128, projection_k: tla.Constexpr=512, projection_k0: tla.Constexpr=128, projection_cols: tla.Constexpr=128, l1_arena_elements: tla.Constexpr=212992, projection_b_offset_elements: tla.Constexpr=8192, l0c_elements: tla.Constexpr=16384, resident_rows: tla.Constexpr=16, wo_sub_k: tla.Constexpr=128, wo_k: tla.Constexpr=256, stagger_wo: tla.Constexpr=False):
    heads = tla.Int32(heads)
    capacity = tla.Int32(capacity)
    batch = tla.Int32(batch)
    deferred = tla.Int32(deferred)
    mapped = tla.Int32(mapped)
    cache_mode = tla.Int32(cache_mode)
    store_raw_gate = tla.Int32(store_raw_gate)
    l1_even = tla.flag('l1_even_free', tla.arch.MTE1, tla.arch.MTE2)
    l1_odd = tla.flag('l1_odd_free', tla.arch.MTE1, tla.arch.MTE2)
    l0_even = tla.flag('l0_even_free', tla.arch.CUBE, tla.arch.MTE1)
    l0_odd = tla.flag('l0_odd_free', tla.arch.CUBE, tla.arch.MTE1)
    l1_ready = tla.flag('l1_ready', tla.arch.MTE2, tla.arch.MTE1)
    wo_ready_even = tla.flag('wo_ready_even', tla.arch.MTE2, tla.arch.MTE1)
    wo_ready_odd = tla.flag('wo_ready_odd', tla.arch.MTE2, tla.arch.MTE1)
    l0_ready = tla.flag('l0_ready', tla.arch.MTE1, tla.arch.CUBE)
    acc_ready = tla.flag('acc_ready', tla.arch.CUBE, tla.arch.FIX)
    acc_free = tla.flag('acc_free', tla.arch.FIX, tla.arch.CUBE)
    cube_group = tla.cross_flag('cube_group', mode=0)
    c2v = tla.cross_flag('from_cube', mode=4)
    v2c = tla.cross_flag('from_vector', mode=4)
    weighted_ready = tla.cross_flag('weighted_qk_ready', mode=4)
    base_ready = tla.cross_flag('checkpoint_base_ready', mode=4)
    weighted_odd = tla.cross_flag('weighted_qk_ready_odd', mode=4)
    base_odd = tla.cross_flag('checkpoint_base_ready_odd', mode=4)
    state_free2 = tla.flag('checkpoint_state_free2', tla.arch.MTE1, tla.arch.MTE2)
    state_ready1 = tla.flag('checkpoint_state_ready1', tla.arch.MTE2, tla.arch.MTE1)
    state_ready2 = tla.flag('checkpoint_state_ready2', tla.arch.MTE2, tla.arch.MTE1)
    acc_ready1 = tla.flag('checkpoint_acc_ready1', tla.arch.CUBE, tla.arch.FIX)
    acc_free1 = tla.flag('checkpoint_acc_free1', tla.arch.FIX, tla.arch.CUBE)
    l1_arena = tla.allocate(l1_arena_elements, tla.BFloat16, tla.AddressSpace.l1, 512)
    a1 = l1_arena
    b1 = l1_arena + projection_b_offset_elements
    a0 = tla.allocate(32768, tla.BFloat16, tla.AddressSpace.l0a, 512)
    b0 = tla.allocate(32768, tla.BFloat16, tla.AddressSpace.l0b, 512)
    c0 = tla.allocate(l0c_elements, tla.Float32, tla.AddressSpace.l0c, 1024)
    coefficient_ptr = tla.allocate(6656, tla.Float32, tla.AddressSpace.ub, 256)
    weighted_qk = tla.make_tensor(coefficient_ptr, tla.make_layout(tla.make_shape(2048), tla.make_stride(1)))
    matrix_layout = tla.make_layout(tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor)
    weighted_matrix = tla.make_tensor(coefficient_ptr, matrix_layout)
    a1_fp = tla.recast_ptr(l1_arena + 196608, dtype=tla.Float32)
    b1_fp = tla.recast_ptr(l1_arena, dtype=tla.Float32)
    a0_fp = tla.recast_ptr(a0, dtype=tla.Float32)
    b0_fp = tla.recast_ptr(b0, dtype=tla.Float32)
    pair_q_layout = tla.make_layout(tla.make_shape(32, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor)
    pair_s_layout = tla.make_layout(tla.make_shape(128, 256), tla.make_stride(1, 128), layoutTag=tla.arch.ColumnMajor)
    pair_c_layout = tla.make_layout(tla.make_shape(32, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor)
    width = heads.to(tla.Int64) * tla.Int64(128)
    with tla.cube():
        project_input_pipelined(x, wi, merged, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l0_ready, acc_ready, acc_free, tile_rows=projection_rows, tile_k=projection_k, sub_k=projection_k0, tile_cols=projection_cols)
        finish_cube_group(cube_group)
        if tla.arch.block_idx() < 16:
            if tla.const_expr(resident_rows < 64):
                project_lowrank_resident_rows(fa, wf, raw, tla.arch.block_idx(), a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, tile_rows=resident_rows)
            else:
                project_lowrank_resident(fa, wf, raw, tla.arch.block_idx(), a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free)
        elif tla.const_expr(resident_rows < 64):
            project_lowrank_resident_rows(ga, wg, gate, tla.arch.block_idx() - 16, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free, tile_rows=resident_rows)
        else:
            project_lowrank_resident(ga, wg, gate, tla.arch.block_idx() - 16, a1, b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, l1_ready, l0_ready, acc_ready, acc_free)
        barrier_c(cube_group, c2v, v2c)
        tla.set_flag(l1_even)
        tla.set_flag(l1_odd)
        tla.set_flag(state_free2)
        tla.set_flag(l0_even)
        tla.set_flag(l0_odd)
        tla.set_flag(acc_free)
        tla.set_flag(acc_free1)
        for tick in tla.range(0, batch + 2, 1):
            if tick > 0 and tick <= batch:
                compute_b = tick - 1
                compute_slot = compute_b % 2
                state_slot = compute_b % 3
                compute_page = pages[compute_b * index_stride]
                compute_length = starts[compute_b + 1] - starts[compute_b]
                if compute_slot == 0:
                    tla.cross_core_wait_flag(weighted_ready, tla.arch.SCALAR, aiv_id=0)
                    tla.cross_core_wait_flag(weighted_ready, tla.arch.SCALAR, aiv_id=1)
                else:
                    tla.cross_core_wait_flag(weighted_odd, tla.arch.SCALAR, aiv_id=0)
                    tla.cross_core_wait_flag(weighted_odd, tla.arch.SCALAR, aiv_id=1)
                if compute_page > 0 and compute_length == 6:
                    if state_slot == 0:
                        tla.wait_flag(l1_ready)
                    elif state_slot == 1:
                        tla.wait_flag(state_ready1)
                    else:
                        tla.wait_flag(state_ready2)
                    if compute_slot == 0:
                        tla.wait_flag(acc_free)
                    else:
                        tla.wait_flag(acc_free1)
                    compute_q_view = tla.make_tensor(a1_fp + compute_slot * 4096, pair_q_layout)
                    compute_q = tla.make_tensor_like(a1_fp + compute_slot * 4096, compute_q_view, layoutTag=tla.arch.zN)
                    compute_s_view = tla.make_tensor(b1_fp + state_slot * 32768, pair_s_layout)
                    compute_s = tla.make_tensor_like(b1_fp + state_slot * 32768, compute_s_view, layoutTag=tla.arch.nZ)
                    compute_c_view = tla.make_tensor(c0 + compute_slot * 8192, pair_c_layout)
                    compute_c = tla.make_tensor_like(c0 + compute_slot * 8192, compute_c_view)
                    for sub in tla.range(0, 4, 1):
                        depth = sub % 2
                        if depth == 0:
                            tla.wait_flag(l0_even)
                        else:
                            tla.wait_flag(l0_odd)
                        qa = tla.tile_view(compute_q, tla.make_shape(32, 32), tla.make_coord(0, sub))
                        sb = tla.tile_view(compute_s, tla.make_shape(32, 256), tla.make_coord(sub, 0))
                        ma = tla.make_tensor_like(a0_fp + depth * 1024, qa)
                        mb = tla.make_tensor_like(b0_fp + depth * 8192, sb)
                        tla.copy(ma, qa)
                        tla.copy(mb, sb)
                        tla.set_flag(l0_ready)
                        tla.wait_flag(l0_ready)
                        tla.mmad(compute_c, ma, mb, init_c=sub == 0, hf32_mode=tla.params.HF32Mode.HF32_DISABLE)
                        if depth == 0:
                            tla.set_flag(l0_even)
                        else:
                            tla.set_flag(l0_odd)
                    if state_slot == 0:
                        tla.set_flag(l1_even)
                    elif state_slot == 1:
                        tla.set_flag(l1_odd)
                    else:
                        tla.set_flag(state_free2)
                    if compute_slot == 0:
                        tla.set_flag(acc_ready)
                    else:
                        tla.set_flag(acc_ready1)
            if tick < batch:
                load_page = pages[tick * index_stride]
                load_length = starts[tick + 1] - starts[tick]
                load_slot = tick % 3
                if load_page > 0 and load_length == 6:
                    if load_slot == 0:
                        tla.wait_flag(l1_even)
                    elif load_slot == 1:
                        tla.wait_flag(l1_odd)
                    else:
                        tla.wait_flag(state_free2)
                    load_s_view = tla.make_tensor(b1_fp + load_slot * 32768, pair_s_layout)
                    load_s = tla.make_tensor_like(b1_fp + load_slot * 32768, load_s_view, layoutTag=tla.arch.nZ)
                    for sid in tla.range(0, 2, 1):
                        load_h = tla.arch.block_idx() + sid * tla.arch.block_num()
                        offset = load_page.to(tla.Int64) * state_pitch + load_h.to(tla.Int64) * tla.Int64(16384)
                        state_t = tla.make_tensor(state.ptr + offset, tla.make_layout(tla.make_shape(128, 128), tla.make_stride(1, 128), layoutTag=tla.arch.ColumnMajor))
                        state_part = tla.tile_view(load_s, tla.make_shape(128, 128), tla.make_coord(0, sid))
                        tla.copy(state_part, state_t)
                    if load_slot == 0:
                        tla.set_flag(l1_ready)
                    elif load_slot == 1:
                        tla.set_flag(state_ready1)
                    else:
                        tla.set_flag(state_ready2)
            if tick > 1:
                output_b = tick - 2
                output_slot = output_b % 2
                output_page = pages[output_b * index_stride]
                output_length = starts[output_b + 1] - starts[output_b]
                if output_page > 0 and output_length == 6:
                    if output_slot == 0:
                        tla.wait_flag(acc_ready)
                    else:
                        tla.wait_flag(acc_ready1)
                    output_c_view = tla.make_tensor(c0 + output_slot * 8192, pair_c_layout)
                    output_c = tla.make_tensor_like(c0 + output_slot * 8192, output_c_view)
                    output_base = tla.make_tensor(coefficient_ptr + 2048 + output_slot * 2048, matrix_layout)
                    diagonal0 = tla.tile_view(output_c, tla.make_shape(16, 128), tla.make_coord(0, 0))
                    diagonal1 = tla.tile_view(output_c, tla.make_shape(16, 128), tla.make_coord(1, 1))
                    tla.copy(output_base, diagonal0, params=tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
                    tla.copy(output_base, diagonal1, params=tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
                    if output_slot == 0:
                        tla.set_flag(acc_free)
                    else:
                        tla.set_flag(acc_free1)
                if output_slot == 0:
                    tla.cross_core_set_flag(base_ready, tla.arch.FIX, aiv_id=0)
                    tla.cross_core_set_flag(base_ready, tla.arch.FIX, aiv_id=1)
                else:
                    tla.cross_core_set_flag(base_odd, tla.arch.FIX, aiv_id=0)
                    tla.cross_core_set_flag(base_odd, tla.arch.FIX, aiv_id=1)
        tla.wait_flag(l1_even)
        tla.wait_flag(l1_odd)
        tla.wait_flag(state_free2)
        tla.wait_flag(l0_even)
        tla.wait_flag(l0_odd)
        tla.wait_flag(acc_free)
        tla.wait_flag(acc_free1)
        wo_b1 = b1
        if tla.const_expr(wo_k != 256):
            wo_b1 = l1_arena + 2 * projection_rows * wo_k
        row_tiles = (x.origin_shape[0] + projection_rows - 1) // projection_rows
        output_columns = (wo.origin_shape[1] + 128 - 1) // 128
        first_tile = tla.arch.block_idx()
        first_column = first_tile // row_tiles
        if first_tile < row_tiles * output_columns:
            for j in tla.range(0, 2, 1):
                first_panel = j
                if tla.const_expr(stagger_wo):
                    first_panel = (j + (first_tile // 4) * (1024 // wo_k)) % (8192 // wo_k)
                weight = tla.tile_view(wo, tla.make_shape(wo_k, 128), tla.make_coord(first_panel, first_column))
                target = tla.make_tensor_like(wo_b1 + j * (wo_k * 128), weight)
                tla.copy(target, weight)
        barrier_c(cube_group, c2v, v2c)
        project_wo_prefetch(gated, wo, out, a1, wo_b1, a0, b0, c0, l1_even, l1_odd, l0_even, l0_odd, wo_ready_even, wo_ready_odd, l0_ready, acc_ready, acc_free, tile_rows=projection_rows, sub_k=wo_sub_k, tile_k=wo_k, stagger=stagger_wo)
    with tla.vector():
        staged_ptr = tla.allocate(8576, tla.Float32, tla.AddressSpace.ub, 256)
        sums_ptr = tla.allocate(1024, tla.Float32, tla.AddressSpace.ub, 256)
        sums = tla.make_tensor(sums_ptr, tla.make_layout(tla.make_shape(1024), tla.make_stride(1)))
        fallback_ptr = tla.allocate(16384, tla.Float32, tla.AddressSpace.ub, 256)
        fallback_state = tla.make_tensor(fallback_ptr, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
        h = tla.arch.sub_block_idx() * tla.arch.block_num() + tla.arch.block_idx()
        feature = (h * 128).to(tla.Int64)
        norm = vector_at(gamma, 0)
        packet_gamma_ptr = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
        packet_gamma = tla.make_tensor(packet_gamma_ptr, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
        tla.copy(packet_gamma, norm)
        dt_vec = vector_at(bias, feature)
        a = a_log[h]
        packet_input_ptr = tla.allocate(3072, tla.BFloat16, tla.AddressSpace.ub, 256)
        packet_history_ptr = tla.allocate(3072, tla.BFloat16, tla.AddressSpace.ub, 256)
        packet_output_ptr = tla.allocate(6144, tla.BFloat16, tla.AddressSpace.ub, 256)
        packet_rank_ptr = tla.allocate(4096, tla.BFloat16, tla.AddressSpace.ub, 256)
        packet_beta_ptr = tla.allocate(128, tla.BFloat16, tla.AddressSpace.ub, 256)
        packet_cw_ptr = tla.allocate(1536, tla.Float32, tla.AddressSpace.ub, 256)
        packet_dt_ptr = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
        packet_input = tla.make_tensor(packet_input_ptr, tla.make_layout(tla.make_shape(3072), tla.make_stride(1)))
        packet_history = tla.make_tensor(packet_history_ptr, tla.make_layout(tla.make_shape(3072), tla.make_stride(1)))
        head_weights = tla.make_tensor(packet_cw_ptr, tla.make_layout(tla.make_shape(3, 512), tla.make_stride(512, 1)))
        source_weights = tla.make_tensor(coeff.ptr + feature * tla.Int64(4), tla.make_layout(tla.make_shape(3, 512), tla.make_stride(heads * 512, 1)))
        local_dt = tla.make_tensor(packet_dt_ptr, tla.make_layout(tla.make_shape(128), tla.make_stride(1)))
        tla.copy(head_weights, source_weights)
        tla.copy(local_dt, dt_vec)
        tla.pipe_barrier(tla.pipes.ALL)
        packet_channel_match = conv_channel == tla.Int64(8)
        packet_time_match = conv_time == tla.Int64(1)
        fast_packet = packet_channel_match and packet_time_match
        barrier_v(c2v, v2c)
        if not fast_packet:
            convolve_qkv_static_shape(merged, coeff, conv, filtered, starts, pages, counts, rows, pending, conv_page, conv_channel, conv_time, index_stride, batch, heads, deferred, mapped, 0, heads)
        for vector_tick in tla.range(0, batch + 1, 1):
            if vector_tick < batch:
                prep_b = vector_tick
                prep_slot = prep_b % 2
                prep_previous_keys = tla.make_tensor(staged_ptr + prep_slot * 4288, tla.make_layout(tla.make_shape(1152), tla.make_stride(1)))
                prep_staged = tla.make_tensor(staged_ptr + prep_slot * 4288 + 128, tla.make_layout(tla.make_shape(4104), tla.make_stride(1)))
                prep_coefficients = tla.make_tensor(coefficient_ptr + 6144 + prep_slot * 256, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
                prep_base_kq = tla.make_tensor(coefficient_ptr + 2048 + prep_slot * 2048, tla.make_layout(tla.make_shape(2048), tla.make_stride(1)))
                prep_packet_output_ptr = packet_output_ptr + prep_slot * 3072
                prep_packet_rank_ptr = packet_rank_ptr + prep_slot * 2048
                prep_q_view = tla.make_tensor(a1_fp + prep_slot * 4096, pair_q_layout)
                prep_pair_q_l1 = tla.make_tensor_like(a1_fp + prep_slot * 4096, prep_q_view, layoutTag=tla.arch.zN)
                prep_page = pages[prep_b * index_stride]
                prep_begin = starts[prep_b]
                prep_end = starts[prep_b + 1]
                prep_length = prep_end - prep_begin
                prep_current = prep_begin.to(tla.Int64) * width
                prep_filtered_begin = prep_begin.to(tla.Int64) * width * tla.Int64(3) + feature
                prep_packet_shape = tla.make_shape(prep_length, 128)
                prep_recurrent_layout = tla.make_layout(prep_packet_shape, tla.make_stride(tla.Int64(3) * width, 1))
                prep_gating_layout = tla.make_layout(prep_packet_shape, tla.make_stride(width, 1))
                prep_beta_at = prep_begin.to(tla.Int64) * tla.Int64(merged.origin_shape[1]) + (heads * 384 + h).to(tla.Int64)
                prep_beta_source = tla.make_tensor(merged.ptr + prep_beta_at, tla.make_layout(tla.make_shape(prep_length, 1), tla.make_stride(merged.origin_shape[1], 1)))
                prep_beta_logits = tla.make_tensor(packet_beta_ptr, tla.make_layout(tla.make_shape(prep_length, 1), tla.make_stride(16, 1)))
                prep_local_layout = tla.make_layout(prep_packet_shape, tla.make_stride(128, 1))
                prep_queries = tla.make_tensor(prep_packet_output_ptr, prep_local_layout)
                prep_keys_in = tla.make_tensor(prep_packet_output_ptr + 1024, prep_local_layout)
                prep_values = tla.make_tensor(prep_packet_output_ptr + 2048, prep_local_layout)
                prep_output_packet = tla.make_tensor(prep_packet_output_ptr, tla.make_layout(tla.make_shape(3072), tla.make_stride(1)))
                prep_decay_logits = tla.make_tensor(prep_packet_rank_ptr, prep_local_layout)
                prep_gate_logits = tla.make_tensor(prep_packet_rank_ptr + 1024, prep_local_layout)
                prep_decay_source = tla.make_tensor(raw.ptr + prep_current + feature, prep_gating_layout)
                prep_gate_source = tla.make_tensor(gate.ptr + prep_current + feature, prep_gating_layout)
                prep_filtered_q = tla.make_tensor(filtered.ptr + prep_filtered_begin, prep_recurrent_layout)
                prep_filtered_k = tla.make_tensor(filtered.ptr + prep_filtered_begin + width, prep_recurrent_layout)
                prep_filtered_v = tla.make_tensor(filtered.ptr + prep_filtered_begin + width + width, prep_recurrent_layout)
                if prep_page > 0 and prep_length > 0:
                    tla.copy(prep_decay_logits, prep_decay_source)
                    tla.copy(prep_gate_logits, prep_gate_source)
                    tla.copy(prep_beta_logits, prep_beta_source)
                    if fast_packet:
                        convolve_packet_dma(merged, conv, head_weights, packet_input, packet_history, prep_output_packet, conv_page, heads, h, prep_page, prep_begin, prep_length, counts[prep_b])
                        if prep_length != 6:
                            tla.copy(prep_filtered_q, prep_queries)
                            tla.copy(prep_filtered_k, prep_keys_in)
                            tla.copy(prep_filtered_v, prep_values)
                    else:
                        tla.copy(prep_queries, prep_filtered_q)
                        tla.copy(prep_keys_in, prep_filtered_k)
                        tla.copy(prep_values, prep_filtered_v)
                    tla.pipe_barrier(tla.pipes.ALL)
                prep_u_base = prep_b.to(tla.Int64) * u_pitch + (h * capacity * 128).to(tla.Int64)
                if prep_page > 0 and prep_length == 6:
                    prepare_verify_tokens_packet_simd(prep_queries, prep_keys_in, prep_decay_logits, prep_gate_logits, prep_beta_logits, local_dt, prep_staged, prep_previous_keys, sums, prep_length, a, lower, cache_mode)
                    prepare_coefficients_simd(prep_staged, weighted_qk, prep_coefficients)
                    prep_weighted_l1 = tla.tile_view(prep_pair_q_l1, tla.make_shape(16, 128), tla.make_coord(tla.arch.sub_block_idx(), 0))
                    tla.copy(prep_weighted_l1, weighted_matrix)
                if prep_slot == 0:
                    tla.cross_core_set_flag(weighted_ready, tla.arch.MTE3, aiv_id=0)
                    tla.cross_core_set_flag(weighted_ready, tla.arch.MTE3, aiv_id=1)
                else:
                    tla.cross_core_set_flag(weighted_odd, tla.arch.MTE3, aiv_id=0)
                    tla.cross_core_set_flag(weighted_odd, tla.arch.MTE3, aiv_id=1)
                tla.pipe_barrier(tla.pipes.ALL)
            if vector_tick > 0:
                done_b = vector_tick - 1
                done_slot = done_b % 2
                done_previous_keys = tla.make_tensor(staged_ptr + done_slot * 4288, tla.make_layout(tla.make_shape(1152), tla.make_stride(1)))
                done_staged = tla.make_tensor(staged_ptr + done_slot * 4288 + 128, tla.make_layout(tla.make_shape(4104), tla.make_stride(1)))
                done_coefficients = tla.make_tensor(coefficient_ptr + 6144 + done_slot * 256, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
                done_base_kq = tla.make_tensor(coefficient_ptr + 2048 + done_slot * 2048, tla.make_layout(tla.make_shape(2048), tla.make_stride(1)))
                done_packet_output_ptr = packet_output_ptr + done_slot * 3072
                done_packet_rank_ptr = packet_rank_ptr + done_slot * 2048
                done_page = pages[done_b * index_stride]
                done_begin = starts[done_b]
                done_end = starts[done_b + 1]
                done_length = done_end - done_begin
                done_current = done_begin.to(tla.Int64) * width
                done_filtered_begin = done_begin.to(tla.Int64) * width * tla.Int64(3) + feature
                done_packet_shape = tla.make_shape(done_length, 128)
                done_recurrent_layout = tla.make_layout(done_packet_shape, tla.make_stride(tla.Int64(3) * width, 1))
                done_gating_layout = tla.make_layout(done_packet_shape, tla.make_stride(width, 1))
                done_beta_at = done_begin.to(tla.Int64) * tla.Int64(merged.origin_shape[1]) + (heads * 384 + h).to(tla.Int64)
                done_beta_source = tla.make_tensor(merged.ptr + done_beta_at, tla.make_layout(tla.make_shape(done_length, 1), tla.make_stride(merged.origin_shape[1], 1)))
                done_beta_logits = tla.make_tensor(packet_beta_ptr, tla.make_layout(tla.make_shape(done_length, 1), tla.make_stride(16, 1)))
                done_local_layout = tla.make_layout(done_packet_shape, tla.make_stride(128, 1))
                done_queries = tla.make_tensor(done_packet_output_ptr, done_local_layout)
                done_keys_in = tla.make_tensor(done_packet_output_ptr + 1024, done_local_layout)
                done_values = tla.make_tensor(done_packet_output_ptr + 2048, done_local_layout)
                done_output_packet = tla.make_tensor(done_packet_output_ptr, tla.make_layout(tla.make_shape(3072), tla.make_stride(1)))
                done_decay_logits = tla.make_tensor(done_packet_rank_ptr, done_local_layout)
                done_gate_logits = tla.make_tensor(done_packet_rank_ptr + 1024, done_local_layout)
                done_decay_source = tla.make_tensor(raw.ptr + done_current + feature, done_gating_layout)
                done_gate_source = tla.make_tensor(gate.ptr + done_current + feature, done_gating_layout)
                done_filtered_q = tla.make_tensor(filtered.ptr + done_filtered_begin, done_recurrent_layout)
                done_filtered_k = tla.make_tensor(filtered.ptr + done_filtered_begin + width, done_recurrent_layout)
                done_filtered_v = tla.make_tensor(filtered.ptr + done_filtered_begin + width + width, done_recurrent_layout)
                done_u_base = done_b.to(tla.Int64) * u_pitch + (h * capacity * 128).to(tla.Int64)
                if done_slot == 0:
                    tla.cross_core_wait_flag(base_ready, tla.arch.SCALAR, aiv_id=0)
                    tla.cross_core_wait_flag(base_ready, tla.arch.SCALAR, aiv_id=1)
                else:
                    tla.cross_core_wait_flag(base_odd, tla.arch.SCALAR, aiv_id=0)
                    tla.cross_core_wait_flag(base_odd, tla.arch.SCALAR, aiv_id=1)
                if done_page > 0 and done_length == 6:
                    solve_finish_packet_fused(done_values, u, done_staged, done_base_kq, done_coefficients, gated, kg, decay_cache, normalized_key_cache, done_keys_in, done_decay_logits, packet_gamma, done_packet_shape, done_gating_layout, done_current, feature, done_length, done_b, heads, h, capacity, kg_pitch, cache_mode, store_raw_gate, eps, done_u_base)
                elif done_page > 0 and done_length > 0:
                    done_state_head = matrix_at(state, done_page.to(tla.Int64) * state_pitch + (h * 16384).to(tla.Int64))
                    with tla.vec.func(mode='simt', thread_block_dim=1024):
                        (done_tid, _, _) = tla.arch.thread_idx()
                        for done_block in tla.range(0, 16, 1):
                            fallback_state[done_block * 1024 + done_tid] = done_state_head[done_tid // 8 * 128 + done_block * 8 + done_tid % 8].to(tla.Float32)
                    tla.pipe_barrier(tla.pipes.ALL)
                    verify_short_chain_static_shape(merged, filtered, raw, gate, gated, kg, u, decay_cache, normalized_key_cache, dt_vec, norm, fallback_state, sums, a, lower, eps, done_begin, done_end, done_b, heads, h, capacity, width, feature, kg_pitch, done_u_base, cache_mode, store_raw_gate)
                elif done_page <= 0:
                    for done_token in tla.range(done_begin, done_end, 1):
                        done_zero = vector_at(gated, done_token.to(tla.Int64) * width + feature)
                        with tla.vec.func(mode='simt', thread_block_dim=128):
                            (done_lane, _, _) = tla.arch.thread_idx()
                            done_zero[done_lane] = tla.BFloat16(0.0)
                    tla.pipe_barrier(tla.pipes.ALL)
        barrier_v(c2v, v2c)
