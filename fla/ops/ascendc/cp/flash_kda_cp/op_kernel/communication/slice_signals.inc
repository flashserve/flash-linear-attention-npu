// SPDX-License-Identifier: BSD-3-Clause
// Included inside FlashKdaCp by slice.h. Keep declaration order.
// Both vector lanes publish before another group can consume a summary.
// Alternate the stamp between successive segments in the same epoch.
__aicore__ inline __gm__ int32_t* SliceLine(__gm__ ScanGroup& g, int phase, int lane)
{
    return reinterpret_cast<__gm__ int32_t*>(g.localSignals) + (Contract::SliceBase + 2*phase + lane)*(LINE_BYTES/4);
}

__aicore__ inline void PublishSlice(__gm__ ScanGroup& target, int phase, int ticket)
{
    if ASCEND_IS_AIV {
        LocalSignal(SliceLine(target, phase, GetSubBlockIdx()), ticket);
    }
}

__aicore__ inline void AwaitSlice(__gm__ ScanGroup& owner, __gm__ ScanGroup& source, int phase, int ticket)
{
    if ASCEND_IS_AIV {
        for (int j=0; j<2; ++j) LocalWait(SliceLine(source, phase, j), ticket, owner);
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
    }
}
