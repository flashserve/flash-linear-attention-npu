// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// A single private tile starts at zero and has no state consumer.
// X is exactly U. Only the product Aqk * U contributes to the output.
template<uint32_t Gate>
__aicore__ __attribute__((noinline)) void LocalTile(__gm__ ScanCache& s, GM_ADDR out, int stride, int rows
#ifdef FLA_CP_SCAN_VARIANT
                                                     , int index = 0
#endif
                                                     )
{
#ifndef FLA_CP_SCAN_VARIANT
    constexpr int index = 0;
#endif
    TPipe pipe;
    if ASCEND_IS_AIV {
        if (rows < BT) {
            // Prepare stores live rows only. Each lane owns the padding of
            // one matrix. Its valid data stays in place until the GM read.
            const bool u = GetSubBlockIdx() == 0;
            const int width = u ? K : BT;
            const int count = (BT - rows) * width;
            LocalTensor<bfloat16_t> pad(TPosition::VECCALC, 0, TILE);
            Duplicate(pad, bfloat16_t(0), count);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(u ? Bytes(s.u) : Bytes(s.aqk))[(index * BT + rows) * width], pad, count);
            Fence<HardEvent::MTE3_V>(pipe);
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        CrossCoreWaitFlag<2, PIPE_MTE2>(3);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Multiply<BT, BT>(pipe, Bytes(s.aqk + index * BT * BT), Bytes(s.u + index * TILE));
        Store<bfloat16_t, BT>(pipe, out, rows, stride);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
    }
}


#ifdef FLA_CP_SCAN_VARIANT
template<uint32_t Gate>
__aicore__ __attribute__((noinline)) void ShortHeads(__gm__ ScanGroup& group, const Inputs& src,
                                                     int h, int pos, int rows, int count, int step)
{
    PrepareBatch<Gate>(group, src, h, pos, rows, 0, Bytes(group.cache.prepare),
                       nullptr, nullptr, nullptr, count, step);
    for (int j = 0; j < count; ++j) {
        auto out = src.output + RowBytes(pos, src.heads, h + j * step);
        LocalTile<Gate>(group.cache, out, src.heads * K, rows, j);
    }
}
#endif

// A private sequence has no peers. Every group, including a spare
// helper, owns a complete session bank. Distribute disjoint (segment,
// head) pairs without consuming any state or credit channel.
template<uint32_t Gate>
__aicore__ __attribute__((noinline)) void PrivatePieces(__gm__ ScanGroup& group, const Inputs& src,
        const __gm__ View& view, GM_ADDR zero, int worker, int team)
{
    int first = worker;
    for (int i = 0; i < view.segments; ++i) {
        const auto& p = view.parts[i];
        if (p.part == ScanPiece::Owner) continue;
        int h = first;
#ifdef FLA_CP_SCAN_VARIANT
        if (p.stop - p.start <= BT) {
            // Preserve the flattened round-robin, even if a group owns one or no head.
            for (; h < view.heads;) {
                const int count = 1 + (h + team < view.heads);
                ShortHeads<Gate>(group, src, h, p.start, p.stop - p.start, count, team);
                h += count * team;
            }
            first = h - view.heads;
            continue;
        }
#endif
        for (; h < view.heads; h += team) {
            for (int pos = p.start, n = 0; pos < p.stop; pos += n) {
                n = p.stop - pos < DIRECT_TOKENS ? p.stop - pos : DIRECT_TOKENS;
                for (int done = 0; done < n;) {
                    const int left = n - done;
                    const int size = left >= 2 * BT ? left / (2 * BT) * (2 * BT) : left;
                    PrepareBatch<Gate>(group, src, h, pos + done, size, done / BT, Bytes(group.cache.prepare));
                    done += size;
                }
#ifndef FLA_CP_SCAN_VARIANT
                if (pos == p.start && n == p.stop - pos && n <= BT) {
                    LocalTile<Gate>(group.cache, src.output + RowBytes(pos, view.heads, h), view.heads * K, n);
                    continue;
                }
#endif
                if (pos == p.start && n < p.stop - pos) Shift(group, zero, -1, -1, 0);
                auto out = src.output + RowBytes(pos, view.heads, h);
                Finish(group, out, view.heads * K, n, (n + BT - 1) / BT, pos + n < p.stop,
                       0, nullptr, nullptr, 0, nullptr, 0, 0,
                       pos == p.start && n == p.stop - pos ? zero : nullptr);
            }
        }
        // Continue the flattened (private piece, head) round-robin.
        first = h - view.heads;
    }
}
