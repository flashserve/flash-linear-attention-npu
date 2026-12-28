// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

namespace FlashKdaCp {
// Side zero is increasing logical rank; side one is decreasing logical rank.
// Each worker and vector lane owns an independent inbox and credit per side.
// The folded middle segment receives on side zero and transmits on side one.
__aicore__ inline void ZigzagWire(__gm__ ScanGroup& g, GM_ADDR channels, GM_ADDR zero,
                                  Segment s, int ticket, bool receive)
{
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int side = receive ? s.part == 1 : s.part != 0;
        auto state = Bytes(g.left.b) + lane * (STATE_BYTES / 2);
        if (receive && s.from < 0) {
            CopyHalf(state, zero + lane * (STATE_BYTES / 2));
        } else if (receive || s.to >= 0) {
            auto slot = channels + (2 * side + lane) * LANE_BYTES;
            Exchange(slot, state, state, receive ? s.from : -1, receive ? -1 : s.to,
                     side ? -ticket : ticket, g.error[lane], SessionFailure(g));
        }
    }
}

template<uint32_t Gate>
__global__ __mix__(1, 2) void KdaCpZigzag(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output, GM_ADDR meta, int epoch, int groups, GM_ADDR wire)
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV {
        worker /= GetSubBlockNum();
    }
    auto* workers = reinterpret_cast<__gm__ ScanGroup*>(arena);
    auto& seed = *reinterpret_cast<__gm__ Summary*>(workers + ArenaGroups);
    auto& g = workers[worker];
    Inputs inputs{q, k, v, gate, beta, aLog, output, view.tokens, view.heads, view.qkGroup,
                  view.mode, view.scale, view.bound};
    auto channels = wire + worker * 4 * LANE_BYTES;
    for (int h = worker; h < view.heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        for (int i = 0; i < view.segments; ++i) {
            const auto& d = view.parts[i];
            Segment s{d.start, d.stop, d.from, d.to, d.part};
            for (int pos = s.start, span = 0; pos < s.stop; pos += span) {
                span = s.stop - pos < DIRECT_TOKENS ? s.stop - pos : DIRECT_TOKENS;
                PrepareBatch<Gate>(g, inputs, h, pos, span);
                if (pos == s.start) ZigzagWire(g, channels, Bytes(seed.b), s, ticket, true);
                const bool carry = pos + span < s.stop || s.to >= 0;
                Finish(g, output + RowBytes(pos, view.heads, h), view.heads * K, span,
                       (span + BT - 1) / BT, carry);
            }
            if (s.to >= 0) ZigzagWire(g, channels, Bytes(seed.b), s, ticket, false);
        }
    }
}
} // namespace FlashKdaCp
