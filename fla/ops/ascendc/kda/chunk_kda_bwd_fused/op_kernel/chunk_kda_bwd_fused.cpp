#include "common_headers.h"

#if KDA_BWD_FUSED_COMPILE
#include "arch35/chunk_kda_bwd_32.h"
#endif

extern "C" __global__ __aicore__ void
chunk_kda_bwd_fused(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR qg,
                    GM_ADDR kg, GM_ADDR vNew, GM_ADDR h, GM_ADDR dO, GM_ADDR rawG, GM_ADDR aLog, GM_ADDR dtBias,
                    GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR ranges, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR db,
                    GM_ADDR dg, GM_ADDR dA, GM_ADDR dBias, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::AscendCUtils::SetOverflow(1);
#ifndef __DAV_C310_VEC__
    AscendC::SetMMLayoutTransform(true);
#endif

    REGISTER_TILING_DEFAULT(ChunkKdaBwdFusedTilingData);
#if KDA_BWD_FUSED_COMPILE
    const auto *tilingData = reinterpret_cast<const __gm__ ChunkKdaBwdFusedTilingData *>(tiling);
    GM_ADDR scratch = nullptr;
    if (workspace != nullptr) {
        AscendC::SetSysWorkspace(workspace);
        scratch = AscendC::GetUserWorkspace(workspace);
    }
    uint64_t block = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        block /= AscendC::GetSubBlockNum();
    }
    for (uint64_t task = block; task < tilingData->taskCount; task += tilingData->blockNum) {
        if (task != block) FinishTask();
        if (TILING_KEY_IS(0)) {
            RunTask<false>(task, tilingData, ranges, scratch, q, k, v, beta, gk, aqk, akk, qg, kg, vNew,
                            h, dO, rawG, aLog, dtBias, qRstd, kRstd, dq, dk, dv, db, dg, dA, dBias);
        } else if (TILING_KEY_IS(1)) {
            RunTask<true>(task, tilingData, ranges, scratch, q, k, v, beta, gk, aqk, akk, qg, kg, vNew,
                           h, dO, rawG, aLog, dtBias, qRstd, kRstd, dq, dk, dv, db, dg, dA, dBias);
        }
    }
#ifdef __DAV_C310_VEC__
    if (tilingData->taskCount > tilingData->headNum) {
        ReduceGate(scratch, dA, dBias, tilingData);
    }
#endif
#else
    (void)tiling;
#endif
}

#undef KDA_BWD_FUSED_COMPILE
