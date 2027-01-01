// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
template<bool StateOnly, bool KeepEntry = false>
__aicore__ inline void Combine(__gm__ ScanGroup& group, __gm__ Summary& right, __gm__ Summary& left)
{
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        // R after L. Consume A_R twice before overwriting it.
        MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.b), Bytes(group.cache.delta));
        // Delta B is visible after the first FIX. The second fence
        // still protects A_R and the incoming slot until both GEMMs retire.
        if constexpr (!StateOnly) {
            CrossCoreSetFlag<2, PIPE_FIX>(5);
            MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.a), Bytes(right.a));
        }
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int row = GetSubBlockIdx() * HALF_H;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> product(TPosition::VECCALC, 32768, HALF_H);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        DataCopy(b, Gm<float>(Bytes(right.b))[row], HALF_H);
        if constexpr (StateOnly) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        } else {
            CrossCoreWaitFlag<2, PIPE_MTE2>(5);
        }
        DataCopy(product, Gm<float>(Bytes(group.cache.delta))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        Add(b, b, product, HALF_H);
        Fence<HardEvent::V_MTE3>(pipe);
        // Whole-segment handoff retires B in place, keeping the entry for replay.
        auto dst = StateOnly && !KeepEntry ? Bytes(left.b) : Bytes(right.b);
        DataCopy(Gm<float>(dst)[row], b, HALF_H);
        if constexpr (!StateOnly) CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}
