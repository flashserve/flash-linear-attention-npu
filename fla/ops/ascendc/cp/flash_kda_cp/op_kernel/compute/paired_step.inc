// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
__aicore__ inline int LocalTail(int len, bool direct, int heads, int Primary, int Aux, PrepPolicy Policy,
                                PrepUse mode = PrepUse::Direct)
{
#ifdef FLA_CP_RAGGED
    if (len > (direct ? DIRECT_TOKENS : CACHE_TILES * BT)) return 0;
#else
    if (len > (direct ? DIRECT_TOKENS : CACHE_TILES * BT) || len % (2 * BT)) return 0;
#endif
    return Aux ? PlanPrepare(len, heads, Primary, Aux, mode, false, Policy).tail : 0;
}

template<int Slot, int Width = K>
__aicore__ inline void PutShadow(TPipe& pipe, __gm__ ScanGroup& group, LocalTensor<float> state,
                                 LocalTensor<bfloat16_t> shadow, int row)
{
    Cast(shadow, state, RoundMode::CAST_RINT, (K / 2 * Width));
    Fence<HardEvent::V_MTE3>(pipe);
    auto target = Slot ? Bytes(group.w) : Bytes(group.cache.shadow);
    DataCopy(Gm<bfloat16_t>(target)[row], shadow, (K / 2 * Width));
    CrossCoreSetFlag<2, PIPE_MTE3>(Slot ? 1 : 0);
}

template<int Slot, int Width = K>
__aicore__ inline void AdvanceOne(TPipe& pipe, __gm__ ScanGroup& group, LocalTensor<float> state,
                                 int t, int lane, int row, __gm__ ScanGroup& bank)
{
    LocalTensor<float> work(TPosition::VECCALC, 98304, (K / 2 * Width));
    LocalTensor<float> decay(TPosition::VECCALC, 131072, K / 2);
    LocalTensor<float> factors(TPosition::VECCALC, 131328, 512);
    DataCopy(decay, Gm<float>(Bytes(bank.cache.gk))[t * K + lane * K / 2], K / 2);
    Fence<HardEvent::MTE2_V>(pipe);
    Exp(decay, decay, K / 2);
    PipeBarrier<PIPE_V>();
    Brcb(factors, decay, 8, {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams p{1, 1, 0, Width / 8, Width / 8, 1};
    Mul(state, state, factors, 64, K / 2, p);
    if constexpr (Width == K) Mul(state[64], state[64], factors, 64, K / 2, p);
    CrossCoreWaitFlag<2, PIPE_MTE2>(Slot ? 2 : 3);
    auto source = Slot ? Bytes(group.right.a) : Bytes(group.cache.delta);
    DataCopy(work, Gm<float>(source)[row], (K / 2 * Width));
    Fence<HardEvent::MTE2_V>(pipe);
    PipeBarrier<PIPE_V>();
    Add(state, state, work, (K / 2 * Width));
    PipeBarrier<PIPE_V>();
    Fence<HardEvent::V_MTE2>(pipe);
    Fence<HardEvent::MTE3_V>(pipe);
}
