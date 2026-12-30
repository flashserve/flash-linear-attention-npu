#pragma once

#include <stdint.h>

#include "kernel_operator.h"

// 与 op_host/chunk_kda_fwd_fused_tiling.h 的 ChunkKdaFwdFusedTilingData 一致。
struct KdaFd32TilingData {
    uint64_t nChunks;
    uint64_t scaleBf16;
    uint64_t gateScaleBits;
    uint64_t headNum;
    uint64_t seqLen;
    uint64_t hasInitialState;
    uint64_t outputFinalState;
    uint64_t qkGroup;
    uint64_t taskCount;
    uint64_t hvNumReal;
    uint64_t blockNum;
    uint64_t varlenMode;
    uint64_t outTokenMajor;
    uint64_t epsilonBits;
    uint64_t gateFlags;
};

constexpr int32_t fractal_len = 16;
constexpr uint32_t l1_window_bytes = 512 * 1024;

// CrossCore event ID；保留现有名称，避免同步协议两端出现不对称的重命名。
constexpr uint32_t FIXtoMTE3_UBReady = 2;
constexpr uint32_t FIXtoV_UBReady = 3;
constexpr uint32_t MTE1toV_UBReady = 5;
constexpr uint32_t VtoFIX_UBRelease = 6;
constexpr uint32_t VtoMTE1_UBRelease = 8;
constexpr uint32_t MTE3toMTE1_L1Ready = 9;
constexpr uint32_t MTE3toMTE1_UBRelease = 11;
constexpr uint32_t MTE1toMTE3_L1Release = 12;
constexpr uint32_t MTE3toFIX_UBRelease = 14;

constexpr uint32_t sync_type_count = 16;
constexpr uint32_t sync_init_flag_count = 8;
constexpr uint32_t cv_sync_mode = 4;             // AIC 与指定 AIV 之间的 mode-4 同步。
constexpr uint32_t sync_phase_period = 15;       // 同一 flagId 每 15 次切换一次滚动相位。
constexpr uint32_t peer_vector_flag_offset = 16; // 另一 AIV 使用的 CrossCore event ID 偏移。

#ifdef __CCE_KT_TEST__
#undef __aicore__
#define __aicore__
#else
#undef __aicore__
#define __aicore__ [aicore]
#endif

#if defined(__DAV_C310_CUBE__)
class SyncCV
{
public:
    uint32_t flagCount[sync_type_count] = {};

    __aicore__ inline void Init()
    {
        for (uint32_t i = 0; i < sync_init_flag_count; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }

    template <uint32_t eventType>
    __aicore__ inline void SetIntraBlock(uint32_t)
    {
        if constexpr (eventType == FIXtoV_UBReady) {
            const uint32_t phase = (flagCount[eventType] / sync_phase_period) & 1U;
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(eventType + phase);
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(eventType + phase + peer_vector_flag_offset);
            flagCount[eventType]++;
        } else if constexpr (eventType == FIXtoMTE3_UBReady) {
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(eventType);
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(eventType + peer_vector_flag_offset);
        } else if constexpr (eventType == MTE1toMTE3_L1Release) {
            const uint32_t phase = (flagCount[eventType] / sync_phase_period) & 1U;
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE1>(eventType + phase);
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE1>(eventType + phase + peer_vector_flag_offset);
            flagCount[eventType]++;
        } else if constexpr (eventType == MTE1toV_UBReady) {
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE1>(eventType);
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE1>(eventType + peer_vector_flag_offset);
        }
    }

    __aicore__ inline void Finalize()
    {
        for (uint32_t i = 0; i < sync_init_flag_count; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }
};
#elif defined(__DAV_C310_VEC__)
class SyncCV
{
public:
    uint32_t flagCount[sync_type_count] = {};

    __aicore__ inline void Init()
    {
        for (uint32_t i = 0; i < sync_init_flag_count; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }

    template <uint32_t eventType>
    __aicore__ inline void SetIntraBlock(uint32_t)
    {
        if constexpr (eventType == VtoFIX_UBRelease) {
            const uint32_t phase = (flagCount[eventType] / sync_phase_period) & 1U;
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_V>(eventType + phase);
            flagCount[eventType]++;
        } else if constexpr (eventType == VtoMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_V>(eventType);
        } else if constexpr (eventType == MTE3toFIX_UBRelease || eventType == MTE3toMTE1_L1Ready) {
            const uint32_t phase = (flagCount[eventType] / sync_phase_period) & 1U;
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE3>(eventType + phase);
            flagCount[eventType]++;
        } else if constexpr (eventType == MTE3toMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE3>(eventType);
        }
    }

    __aicore__ inline void Finalize()
    {
        for (uint32_t i = 0; i < sync_init_flag_count; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }
};
#endif

namespace KdaForward::Chunk32
{
// After drain, reuse two fixed-phase channels for a block-local rendezvous.
// Both AIVs must finish before Cube releases either to reuse the next layout.
__aicore__ inline void FinishTask()
{
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C310_CUBE__)
    AscendC::CrossCoreWaitFlag<cv_sync_mode, PIPE_MTE1>(MTE3toMTE1_UBRelease);
    AscendC::CrossCoreWaitFlag<cv_sync_mode, PIPE_MTE1>(MTE3toMTE1_UBRelease + peer_vector_flag_offset);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(FIXtoMTE3_UBReady);
    AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_FIX>(FIXtoMTE3_UBReady + peer_vector_flag_offset);
#elif defined(__DAV_C310_VEC__)
    AscendC::CrossCoreSetFlag<cv_sync_mode, PIPE_MTE3>(MTE3toMTE1_UBRelease);
    AscendC::CrossCoreWaitFlag<cv_sync_mode, PIPE_MTE3>(FIXtoMTE3_UBReady);
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
}

class ScheduleKernel
{
protected:
    SyncCV syncCV;

    template <pipe_t pipe, uint32_t event> __aicore__ inline void Wait()
    {
        uint32_t flag = event;
        if constexpr (event == MTE3toMTE1_L1Ready || event == VtoFIX_UBRelease || event == MTE3toFIX_UBRelease ||
                      event == FIXtoV_UBReady || event == MTE1toMTE3_L1Release)
        {
            flag += (syncCV.flagCount[event]++ / sync_phase_period) & 1U;
        }
        AscendC::CrossCoreWaitFlag<cv_sync_mode, pipe>(flag);
#if defined(__DAV_C310_CUBE__)
        // Cube consumes the matching signal from each AIV.
        AscendC::CrossCoreWaitFlag<cv_sync_mode, pipe>(flag + peer_vector_flag_offset);
#endif
    }
};
} // namespace KdaForward::Chunk32
