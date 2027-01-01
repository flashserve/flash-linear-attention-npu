// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// Paired states are read exactly once by their owning vector lane.
// An empty entry means the preceding window left a private carry.
struct PairEntry {
    GM_ADDR src = nullptr;
    int peer = -1;
    int ticket = 0;
};

#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
__aicore__ inline PairEntry AcquireEntry(__gm__ ScanGroup& group, GM_ADDR zero, Segment part, int ticket)
{
    if (part.from < 0) return {zero, -1, 0};
    const int lane = GetSubBlockIdx();
    StateChannel link(Bytes(Channels(group).cutChannel[lane]), STATE_BYTES);
    if (link.Wait(link.ready, ticket, SessionFailure(group))) {
        return {link.data, part.from, ticket};
    }
    aclshmemx_signal_op(group.error[lane], 3, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
    return {zero, -1, 0};
}
#endif

template<int Width = K, bool Ragged = false, class Join = PrepareJoin>
__aicore__ inline void FinishPair(__gm__ ScanGroup& group, __gm__ ScanGroup& owner, GM_ADDR output, int heads,
                                 int tiles, bool carry, int gap, const Join* join, GM_ADDR eye = nullptr,
                                 int column = 0, __gm__ ScanGroup* other = nullptr, int pairStep = FLA_CP_BASE_BANKS,
                                 int lastRows = BT, PairEntry entry = {})
{
    TPipe pipe;
    auto& cache = group.cache;
    auto& state = Width != K ? owner : group;
    auto& mate = Width != K ? *other : group;
    if ASCEND_IS_AIC {
        OutputCube core;
        if constexpr (Width != K) {
            core.Copy<BT, BT>(OutputCube::I_POS, eye);
        } else {
            core.PrepareI(cache);
        }
        for (int t = 0; t < tiles; ++t) {
            if (join && t == join->tile) join->Wait(group);
            auto dst = output + (t * BT * heads * K + column) * 2;
            const int valid = Ragged && t + 1 == tiles ? lastRows : BT;
            core.LocalStep<false, Width, Ragged>(pipe, cache, t, dst, heads * K, nullptr, &state, column, valid);
            core.LocalStep<true, Width, Ragged>(pipe, mate.cache, gap + t, dst + pairStep * K * 2, heads * K,
                                        nullptr, &state, column, valid);
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx(), row = lane * (K / 2 * Width);
        LocalTensor<float> a(TPosition::VECCALC, 0, (K / 2 * Width));
        LocalTensor<float> b(TPosition::VECCALC, 32768, (K / 2 * Width));
        LocalTensor<bfloat16_t> tmp0(TPosition::VECCALC, 65536, (K / 2 * Width));
        LocalTensor<bfloat16_t> tmp1(TPosition::VECCALC, 81920, (K / 2 * Width));
        constexpr bool columns = Width != K;
        constexpr int half = (K / 2) * Width;
        static_assert(!columns || Width * 2 == K);
#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
        // right.a remains dedicated to the second contraction's delta.
        auto pair = lane ? Bytes(owner.left.a) : Bytes(owner.left.b);
        auto payload = columns ? Bytes(owner.right.b) + (2 * row) * sizeof(float) : pair;
        auto h0 = Gm<float>(payload);
        auto h1 = h0[half];
        auto src = Gm<float>(entry.src ? entry.src : payload);
        DataCopy(a, src, half);
        DataCopy(b, src[half], half);
        if (entry.peer >= 0) {
            // The MTE2 reads must retire before the scalar credit store.
            // The following update consumes the private UB copies only.
            Fence<HardEvent::MTE2_S>(pipe);
            StateChannel(Bytes(Channels(owner).cutChannel[lane]), STATE_BYTES).Release(entry.peer, entry.ticket);
        }
#else
        auto h0 = Gm<float>(Bytes(owner.right.b))[columns ? 2 * row : row];
        auto h1 = columns ? Gm<float>(Bytes(owner.right.b))[2 * row + half]
                          : Gm<float>(Bytes(owner.left.b))[row];
        DataCopy(a, h0, half);
        DataCopy(b, h1, half);
#endif
        Fence<HardEvent::MTE2_V>(pipe);
        PutShadow<0, Width>(pipe, state, a, tmp0, row);
        for (int t = 0; t < tiles; ++t) {
            if (join && t == join->tile) join->Wait(group);
            PutShadow<1, Width>(pipe, state, b, tmp1, row);
            AdvanceOne<0, Width>(pipe, state, a, t, lane, row, group);
            if (t + 1 < tiles) {
                PutShadow<0, Width>(pipe, state, a, tmp0, row);
            }
            AdvanceOne<1, Width>(pipe, state, b, gap + t, lane, row, mate);
        }
        if (carry) {
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(h0, a, (K / 2 * Width));
            DataCopy(h1, b, (K / 2 * Width));
        }
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}
