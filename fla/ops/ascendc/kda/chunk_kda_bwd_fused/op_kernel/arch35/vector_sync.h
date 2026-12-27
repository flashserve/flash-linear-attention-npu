#pragma once
#include "layout.h"
namespace KdaBackward {
class VectorSync {
public:
    uint32_t cnt[16] = {};

    __aicore__ inline void Init()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }

    template <uint32_t type>
    __aicore__ inline void Signal()
    {
        if constexpr (type == VtoFIX_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(type + ((cnt[type] / 15) & 1));
            cnt[type]++;
        } else if constexpr (type == VtoMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(type);
        } else if constexpr (type == MTE3toFIX_UBRelease || type == MTE3toMTE1_L1Ready) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(type + ((cnt[type] / 15) & 1));
            cnt[type]++;
        } else if constexpr (type == MTE3toMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(type);
        }
    }

    // The schedule already expanded the producer FIFO for Fill/Steady/Drain.
    // A single pair has no steady phase and uses its own boundary counts.
    template <uint32_t type, uint32_t count>
    __aicore__ inline void Wait()
    {
#pragma unroll
        for (uint32_t i = 0; i < count; ++i) {
            if constexpr (type == FIXtoV_UBReady)
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(type + ((cnt[type] / 15) & 1));
            if constexpr (type == MTE1toV_UBReady)
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(type);
            if constexpr (type == FIXtoMTE3_L1Release || type == MTE1toMTE3_L1Release)
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type + ((cnt[type] / 15) & 1));
            if constexpr (type == FIXtoMTE3_UBReady)
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type);
            cnt[type]++;
        }
    }

    __aicore__ inline void Finalize()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }
};


} // namespace KdaBackward
