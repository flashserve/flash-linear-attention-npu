// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// The host chooses one immutable cut per segment. Only a nonempty
// prefix is summarized. Preserve its original entry for the final pass.
template<uint32_t Gate>
__aicore__ inline void RunCut(__gm__ ScanGroup& group, __gm__ Summary& seed, const Inputs& inputs, Segment seg,
                              int h, int heads, GM_ADDR output, int ticket, int tiles, const PrepareJoin* join,
                              const PrepareJoin* next = nullptr, bool continued = false, bool more = false)
{
    const int len = seg.stop - seg.start;
    const int capacity = tiles ? CACHE_TILES * BT : DIRECT_TOKENS;
    const bool resident = len <= capacity;
    constexpr bool allowWhole = FLA_CP_CUT_PARTS == 2 && EARLY_WEIGHTS;
    const bool whole = allowWhole && tiles > 0 && tiles == 1 + (len - 1) / BT;
    const int prefix = whole ? len : tiles * BT;
    auto dst = output + RowBytes(seg.start, heads, h);
    if (resident && !join) {
        PrepareBatch<Gate>(group, inputs, h, seg.start, len);
    }
    for (int start = 0, span = 0; start < prefix; start += span) {
        span = prefix - start < capacity ? prefix - start : capacity;
        if (!resident) {
            PrepareBatch<Gate>(group, inputs, h, seg.start + start, span);
        }
        const int count = allowWhole ? (span + BT - 1) / BT : span / BT;
        // A partial cut may cross into the helper's interval. Join at
        // its first consumer, even if the suffix starts past that block.
        const auto* incoming = join && join->tile < count ? join : nullptr;
        AdvanceSummary(group, seed, start, count, span, incoming);
        if (incoming) join = nullptr;
    }
    if (whole) {
        // Receive only after the local summary is complete. Its FP32 B output
        // now owns the outgoing state. Replay reads the original left.b.
        if ASCEND_IS_AIV {
            CutTransfer(group, Bytes(seed.b), seg, ticket, true);
        }
        Combine<true, true>(group, group.right, group.left);
        if ASCEND_IS_AIV {
            CutTransfer(group, Bytes(seed.b), seg, ticket, false, true);
        }
    }
    // A cut ending at or before the handoff still owes the suffix join.
    if constexpr (FLA_CP_CUT_PARTS == 0) {
        if (!whole && join) {
            join->Wait(group);
        }
    }
    for (int start = prefix, span = 0; start < len; start += span) {
        span = len - start < capacity ? len - start : capacity;
        if (!resident) {
            PrepareBatch<Gate>(group, inputs, h, seg.start + start, span);
        }
        if (start == prefix && !continued) {
            if ASCEND_IS_AIV {
                CutTransfer(group, Bytes(seed.b), seg, ticket, true);
            }
            if (prefix) {
                if ASCEND_IS_AIV {
                    int offset = GetSubBlockIdx() * STATE_BYTES / 2;
                    CopyHalf(Bytes(group.left.a) + offset, Bytes(group.left.b) + offset);
                }
                Combine<true>(group, group.right, group.left);
            }
        }
        Finish(group, dst + RowBytes(start, heads, 0), heads * K, span, (span + BT - 1) / BT,
               start + span < len || more || seg.to >= 0, resident ? tiles : 0, prefix ? nullptr : next,
               FLA_CP_CUT_PARTS ? join : nullptr);
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        int offset = lane * STATE_BYTES / 2;
        auto state = Bytes(group.left.b) + offset;
        if (!whole && !more) {
            CutTransfer(group, Bytes(seed.b), seg, ticket, false);
        }
        // The outgoing state is acknowledged before its local slot is reused.
        if (prefix && !whole) {
            CopyHalf(state, Bytes(group.left.a) + offset);
        }
    }
    for (int start = 0, span = 0; start < prefix; start += span) {
        span = prefix - start < capacity ? prefix - start : capacity;
        if (!resident) {
            PrepareBatch<Gate>(group, inputs, h, seg.start + start, span);
        }
        const int count = allowWhole ? (span + BT - 1) / BT : span / BT;
        Finish(group, dst + RowBytes(start, heads, 0), heads * K, span, count, start + span < prefix, 0, next);
    }
}

// Only resident, complete pairs are eligible. Their two H tensors are
// independent and never alias an active summary or partial-tile output.
// The worker and helper use the same integer tile budget as the Host.
__host__ __aicore__ inline PrepSplit PlanPrepare(int len, int heads, int workers, int helpers, PrepUse use,
                                                 bool bank = false, PrepPolicy policy = PrepPolicy::Mixed)
{
    return SplitPrepare(len, heads, workers, helpers, use, bank, BT,
                        TileCache<CACHE_TILES>::Capacity - CACHE_TILES, policy);
}
