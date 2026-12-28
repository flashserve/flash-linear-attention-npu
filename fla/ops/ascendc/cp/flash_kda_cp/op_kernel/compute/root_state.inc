// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3_multiroot.h. Keep declaration order.
__aicore__ inline void MrState(__gm__ ScanGroup& group, __gm__ Summary& right, __gm__ Summary& left, __gm__ Summary& result)
{
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        // B = A_right * B_left + B_right. A is a separate task.
        MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.b), Bytes(group.cache.delta));
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int row = GetSubBlockIdx() * HALF_H;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> product(TPosition::VECCALC, 32768, HALF_H);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        DataCopy(b, Gm<float>(Bytes(right.b))[row], HALF_H);
        CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        DataCopy(product, Gm<float>(Bytes(group.cache.delta))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        Add(b, b, product, HALF_H);
        Fence<HardEvent::V_MTE3>(pipe);
        auto dst = Bytes(result.b);
        DataCopy(Gm<float>(dst)[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}
