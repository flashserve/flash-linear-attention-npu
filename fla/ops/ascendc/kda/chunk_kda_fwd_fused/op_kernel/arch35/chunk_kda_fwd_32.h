#pragma once

#include "chunk_kda_fwd_32_common.h"

namespace KdaForward::Chunk32 {
struct ExportBuffers {
    __gm__ uint8_t *aqk, *akk, *gk, *qg, *kg, *vNew, *h;
    __gm__ uint8_t *qHat, *kHat, *qRstd, *kRstd, *betaEff;
};
}

#include "head1/layout.h"
#include "head2/layout.h"
#include "schedule_sync.h"
#if defined(__DAV_C310_CUBE__)
#include "cube_ops.h"
#include "head1/cube_schedule.h"
#include "head2/cube_schedule.h"
#elif defined(__DAV_C310_VEC__)
#include "vector_compute.h"
#include "vector_ops.h"
#include "head1/vector_schedule.h"
#include "head2/vector_schedule.h"
#endif

namespace KdaForward {
namespace Chunk32 {

template <bool Full>
__aicore__ inline void Run(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR attnOut, GM_ADDR finalState, const ExportBuffers &exports, GM_ADDR tiling)
{
    const __gm__ KdaFd32TilingData *td = reinterpret_cast<const __gm__ KdaFd32TilingData *>(tiling);
    uint32_t block = AscendC::GetBlockIdx();
#if defined(__DAV_C310_VEC__)
    block /= AscendC::GetSubBlockNum();
#endif
    const uint64_t heads = td->hvNumReal;
    const uint64_t blocks = td->blockNum;
    const uint64_t base = heads / blocks;
    const uint64_t extra = heads % blocks;
    uint64_t chunkBegin = 0;
    uint64_t nextSeq = 0;
    // Count this block's strided assignments per sequence, then map them to adjacent heads.
    for (uint64_t index = block; index < td->taskCount;) {
        const uint64_t seq = index / heads;
        const uint64_t lane = index % heads;
        const uint64_t count = base + (lane < extra);
        const uint64_t first = seq * heads + lane * base + (lane < extra ? lane : extra);
        uint64_t start = 0;
        uint64_t length = td->seqLen;
        if (td->varlenMode) {
            const auto cu = reinterpret_cast<const __gm__ int64_t *>(cuSeqlens);
            // Advance the packed state offset only across newly visited sequences.
            for (; nextSeq < seq; ++nextSeq) {
                chunkBegin += (cu[nextSeq + 1] - cu[nextSeq] + 31) / 32;
            }
            start = cu[seq];
            length = cu[seq + 1] - start;
        } else {
            chunkBegin = seq * ((length + 31) / 32);
        }
        for (uint64_t offset = 0; offset < count; offset += 2) {
            if (index != block || offset != 0) {
                FinishTask();
            }
            const uint32_t task = first + offset;
            const uint64_t flat = td->varlenMode ? task % heads : task;
            const uint64_t remaining = count - offset;
            if (remaining >= 2) {
                const int steps = static_cast<int>((length + 63) / 64);
#if defined(__DAV_C310_CUBE__)
                if (steps) {
                    H2U1::CubeSchedule schedule;
                    schedule.Init();
                    if constexpr (Full) {
                        schedule.SetExport(exports, flat * td->seqLen + start, td->seqLen, length);
                    }
                    schedule.RunPairs(steps);
                }
#elif defined(__DAV_C310_VEC__)
                H2U1::VectorSchedule<Full> schedule;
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
                    if constexpr (Full) {
                        schedule.SetExport(exports, flat * td->seqLen + start, td->seqLen, length);
                    }
                    schedule.RunPairs(steps);
                }
#elif defined(__DAV_C310_VEC__)
                H1U2::VectorSchedule<Full> schedule;
                schedule.kdaImp0.Init(td, aLog, g, q, k, v, beta, dtBias, attnOut, initialState, finalState,
                                       task, 0, start, length, exports, chunkBegin);
                schedule.kdaImp1.Init(td, aLog, g, q, k, v, beta, dtBias, attnOut, initialState, finalState,
                                       task, 0, start, length, exports, chunkBegin);
                schedule.RunPairs(steps);
#endif
            }
        }
        index += count * blocks;
    }
}

} // namespace Chunk32
} // namespace KdaForward
