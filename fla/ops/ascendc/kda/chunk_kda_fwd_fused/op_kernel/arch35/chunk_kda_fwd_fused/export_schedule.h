#pragma once

namespace KdaForward::Chunk32 {
struct ExportBuffers {
    __gm__ uint8_t *aqk, *akk, *gk, *qg, *kg, *vNew, *h;
    __gm__ uint8_t *qHat, *kHat, *qRstd, *kRstd, *betaEff;
};
}

#include "h1u2/layout.h"
#include "h2u1/layout.h"
#include "schedule_sync.h"
#if defined(__DAV_C310_CUBE__)
#include "cube_ops.h"
#include "h1u2/cube_schedule.h"
#include "h2u1/cube_schedule.h"
#elif defined(__DAV_C310_VEC__)
#include "resident_head.h"
#include "vector_ops.h"
#include "h1u2/vector_schedule.h"
#include "h2u1/vector_schedule.h"
#endif

namespace KdaForward {
namespace Chunk32 {

__aicore__ inline void RunExport(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR attnOut, GM_ADDR finalState, const ExportBuffers &exports, GM_ADDR tiling)
{
    const __gm__ KdaFd32TilingData *td = reinterpret_cast<const __gm__ KdaFd32TilingData *>(tiling);
    uint32_t block = AscendC::GetBlockIdx();
#if defined(__DAV_C310_VEC__)
    block /= AscendC::GetSubBlockNum();
#endif
    // Each sequence starts with two-head blocks and ends with single-head blocks.
    const uint32_t blocksPerSeq = td->blockNum / (td->taskCount / td->hvNumReal);
    const uint32_t seq = block / blocksPerSeq;
    const uint32_t local = block % blocksPerSeq;
    const uint32_t pairs = td->hvNumReal - blocksPerSeq;
    const uint32_t task = seq * td->hvNumReal + local + (local < pairs ? local : pairs);
    uint64_t start = 0;
    uint64_t length = td->seqLen;
    uint64_t chunkBegin = seq * ((length + 31) / 32);
    if (td->varlenMode) {
        const auto cu = reinterpret_cast<const __gm__ int64_t *>(cuSeqlens);
        chunkBegin = 0;
        for (uint32_t i = 0; i < seq; ++i) {
            chunkBegin += (cu[i + 1] - cu[i] + 31) / 32;
        }
        start = cu[seq];
        length = cu[seq + 1] - start;
    }
    const uint64_t flat = td->varlenMode ? task % td->hvNumReal : task;
    if (local < pairs) {
        const int steps = static_cast<int>((length + 63) / 64);
#if defined(__DAV_C310_CUBE__)
        if (steps) {
            H2U1::CubeSchedule schedule;
            schedule.Init();
            schedule.SetExport(exports, flat * td->seqLen + start, td->seqLen, length);
            schedule.RunPairs(steps);
        }
#elif defined(__DAV_C310_VEC__)
        H2U1::VectorSchedule schedule;
        schedule.kdaImp0.Init(td, aLog, g, q, k, v, beta, dtBias, attnOut, initialState, finalState,
                               task, 0, start, length, exports, chunkBegin);
        schedule.kdaImp1.Init(td, aLog, g, q, k, v, beta, dtBias, attnOut, initialState, finalState,
                               task, 1, start, length, exports, chunkBegin);
        schedule.RunPairs(steps);
#endif
    } else {
        const int steps = static_cast<int>((length + 127) / 128);
#if defined(__DAV_C310_CUBE__)
        if (steps) {
            H1U2::CubeSchedule schedule;
            schedule.Init();
            schedule.SetExport(exports, flat * td->seqLen + start, td->seqLen, length);
            schedule.RunPairs(steps);
        }
#elif defined(__DAV_C310_VEC__)
        H1U2::VectorSchedule schedule;
        schedule.kdaImp0.Init(td, aLog, g, q, k, v, beta, dtBias, attnOut, initialState, finalState,
                               task, 0, start, length, exports, chunkBegin);
        schedule.kdaImp1.Init(td, aLog, g, q, k, v, beta, dtBias, attnOut, initialState, finalState,
                               task, 0, start, length, exports, chunkBegin);
        schedule.RunPairs(steps);
#endif
    }
}

} // namespace Chunk32
} // namespace KdaForward
