// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3_multiroot.h. Keep declaration order.
// A and B are disjoint outputs. The A worker waits for both lane
// publications before its first MTE2 load, then publishes after FIX.
__aicore__ inline void MrLinear(__gm__ Summary& right, __gm__ Summary& left, __gm__ Summary& result)
{
    if ASCEND_IS_AIV {
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        CrossCoreWaitFlag<2, PIPE_MTE2>(1);
    }
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.a), Bytes(result.a));
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
}

// Local products publish A and B on separate lines. A_right * A_left
// never consumes B. The B task consumes A_right, B_right and B_left.
// A remote leaf keeps the two-lane acquire protocol in MrReceive.
__aicore__ inline void WaitLocalOperand(__gm__ ScanGroup& g, int version, int token, bool needA, bool needB)
{
    if (version == 0) {
        const auto slot = MrSlot(g, 0);
        // One-matrix reads do not depend on the peer lane. Keep both
        // acquires on a state task's right input (both lanes read B).
        if (needA && needB) MrReceive(slot, token, g);
        else LocalWait(StateChannel(slot, sizeof(Summary) + (needA ? 2 * LINE_BYTES : 0)).ready, token, g);
    } else {
        if (needB) LocalWait(MrFlag(g, version), token, g);
        if (needA) LocalWait(MrFlag(g, 5 + version), token, g);
    }
}
