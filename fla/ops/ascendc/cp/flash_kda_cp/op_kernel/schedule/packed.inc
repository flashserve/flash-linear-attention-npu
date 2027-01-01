// SPDX-License-Identifier: BSD-3-Clause
// Indexed paths keep compact wire slots separate from tensor ordinals.
__aicore__ inline const __gm__ int32_t *WirePiece(GM_ADDR meta, int slot)
{
    return reinterpret_cast<const __gm__ int32_t*>(meta) + Contract::WireBase + slot*Contract::WireWords;
}

__aicore__ inline int WireCount(GM_ADDR meta)
{
    return reinterpret_cast<const __gm__ int32_t*>(meta)[Contract::WireCountWord];
}

// No remote channel, stripe state or slice signal is touched after the
// worker has completed its last participating chain. Every private task
// owns one segment/head and starts from its own seed, even on a replay.
template<uint32_t Gate>
__aicore__ inline void PackedPrivate(__gm__ ScanGroup& g, __gm__ Summary& seed, Inputs& inputs,
    int worker, int groups, GM_ADDR meta, GM_ADDR initial, GM_ADDR final, GM_ADDR output)
{
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    const int linked = WireCount(meta);
    if (view.segments == linked) return;
    const auto edges = *reinterpret_cast<__gm__ uint64_t*>(meta + Contract::LocalEdgesWord*4);
    const auto addr = *reinterpret_cast<__gm__ uint64_t*>(meta + Contract::TaskListWord*4);
    const auto* local = reinterpret_cast<const __gm__ int32_t*>(edges);
    const auto* tasks = reinterpret_cast<const __gm__ Contract::SegmentTask*>(addr);
    const int heads = view.heads;
    inputs.savePrepare = true;
    // With no optional task buffer use one ordered walk per owned head.
    // Count the skipped wire pieces in the chunk prefix but never run them.
    const int waves = worker < heads ? (heads-1-worker)/groups+1 : 0;
    const int64_t jobs = int64_t(view.segments-linked)*heads;
    const int64_t total = addr ? (jobs+groups-1-worker)/groups : int64_t(waves)*view.segments;
    uint64_t prefix = 0;
    for (int64_t step = 0; step < total; ++step) {
        const int64_t task = step*groups+worker;
        const int h = addr ? int(task%heads) : worker + int(step/view.segments)*groups;
        const int slot = addr ? linked + int(task/heads) : int(step%view.segments);
        const int i = addr ? tasks[slot].segment : slot;
        const int start = local[i], stop = local[i+1];
        if (addr) prefix = tasks[slot].firstChunk;
        else {
            if (!i) prefix = 0;
            const auto& d = view.parts[i >= view.parts[0].stop];
            if ((i == d.start && d.from != Contract::Boundary) ||
                (i+1 == d.stop && d.to != Contract::Boundary)) {
                prefix += (stop-start+BT-1)/BT;
                continue;
            }
        }
        for (int pos = start, span = 0; pos < stop; pos += span) {
            span = stop-pos < DIRECT_TOKENS ? stop-pos : DIRECT_TOKENS;
            const int tiles = (span+BT-1)/BT;
            PrepareBatch<Gate>(g, inputs, h, pos, span);
            if (pos == start) {
                auto entry = initial ? StateEntry(g,StateRow(initial,i,heads,h),view.mode & Contract::StateVK)
                                     : Bytes(seed.b);
                if ASCEND_IS_AIV {
                    const int off = GetSubBlockIdx()*STATE_BYTES/2;
                    CopyHalf(Bytes(g.left.b)+off,entry+off);
                }
            }
            FinishExtended(g,output+RowBytes(pos,heads,h),heads*K,span,tiles,pos+span < stop,
                           pos+span == stop ? StateRow(final,i,heads,h) : nullptr,view.mode & Contract::StateVK,
                           inputs.io,prefix*heads+h,uint64_t(h)*view.tokens+pos,
                           pos == start && (initial || !i || (inputs.io && inputs.io->segmented))
                               ? int64_t(i)*heads+h : -1);
            prefix += tiles;
        }
    }
}
