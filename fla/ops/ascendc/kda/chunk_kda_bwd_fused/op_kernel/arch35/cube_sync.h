#pragma once
#include "layout.h"
namespace KdaBackward {
class CubeSync {
public:
    uint32_t cnt[16] = {};

    __aicore__ inline void Init()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }

    template <uint32_t type>
    __aicore__ inline void Signal()
    {
        if constexpr (type == FIXtoMTE3_L1Release || type == FIXtoV_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1));
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1) + 16);
            cnt[type]++;
        } else if constexpr (type == FIXtoMTE3_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type + 16);
        } else if constexpr (type == MTE1toMTE3_L1Release) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1));
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1) + 16);
            cnt[type]++;
        } else if constexpr (type == MTE1toV_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type + 16);
        }
    }

    // The schedule already expanded the producer FIFO for Fill/Steady/Drain.
    // A single pair has no steady phase and uses its own boundary counts.
    template <uint32_t type, uint32_t count>
    __aicore__ inline void Wait()
    {
#pragma unroll
        for (uint32_t i = 0; i < count; ++i) {
            if constexpr (type == VtoFIX_UBRelease || type == MTE3toFIX_UBRelease) {
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1));
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1) + 16);
                cnt[type]++;
            }
            if constexpr (type == MTE3toMTE1_L1Ready) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1));
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1) + 16);
                cnt[type]++;
            }
            if constexpr (type == VtoMTE1_UBRelease || type == MTE3toMTE1_UBRelease) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type);
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + 16);
            }
        }
    }

    __aicore__ inline void Finalize()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }
};


} // namespace KdaBackward
