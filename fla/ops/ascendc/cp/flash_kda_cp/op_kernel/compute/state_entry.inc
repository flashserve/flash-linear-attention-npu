// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by zigzag.h. Keep declaration order.
#ifdef FLA_CP_EXTENDED
__aicore__ inline GM_ADDR StateRow(GM_ADDR base, int segment, int heads, int head)
{
    return base ? base + (uint64_t(segment) * heads + head) * STATE_BYTES : nullptr;
}

// Only a true origin enters this function. The summary has finished,
 // so its private temporary left.a is available until the entry is copied.
__aicore__ inline GM_ADDR StateEntry(__gm__ ScanGroup& g, GM_ADDR src, bool vk)
{
    if (!vk) return src;
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int lane = GetSubBlockIdx();
        LocalTensor<float> tile(TPosition::VECCALC,0,HALF_H);
        LocalTensor<float> dest(TPosition::VECCALC,32768,HALF_H);
        DataCopy(tile,Gm<float>(src)[lane*K/2],DataCopyParams{K,K/16,K/16,0});
        Fence<HardEvent::MTE2_V>(pipe);
        TransposeState<true>(pipe,tile,dest);
        DataCopy(Gm<float>(Bytes(g.left.a))[lane*HALF_H],dest,HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
    return Bytes(g.left.a);
}

// Collapse the first leaf to a state before the first B-only transmission.
// A continuation never observes an external seed, including a local turn.
__aicore__ inline void CloseOrigin(__gm__ ScanGroup& g, GM_ADDR entry)
{
    if ASCEND_IS_AIV {
        const auto off = GetSubBlockIdx() * (STATE_BYTES/2);
        CopyHalf(Bytes(g.left.b) + off, entry + off);
    }
    Combine<true, true>(g, g.right, g.left);
}
#endif
