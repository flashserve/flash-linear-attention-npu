/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once
#include "kernel_utils/compat/ascend950_fixpipe.h"
#include "../../chunk_gdn2_fwd_prepare/op_kernel/chunk_gdn2_fwd_prepare_struct.h"
#if __has_include("../../../kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_finalize.h")
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "../../../kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_finalize.h"
#else
#include "../../../kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_finalize.h"
#endif
#include "../../../gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "../../../gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/arch35/gemm/kernel/gdn_fwd_h_kernel.hpp"
#else
#include "../../../gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/gemm/kernel/gdn_fwd_h_kernel.hpp"
#endif
#else
// CANN stages operator directories without the gdn/kda group directories.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "../../chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_finalize.h"
#else
#include "../../chunk_kda_fwd/op_kernel/chunk_kda_fwd_finalize.h"
#endif
#include "../../chunk_gated_delta_rule_fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "../../chunk_gated_delta_rule_fwd_h/op_kernel/arch35/gemm/kernel/gdn_fwd_h_kernel.hpp"
#else
#include "../../chunk_gated_delta_rule_fwd_h/op_kernel/gemm/kernel/gdn_fwd_h_kernel.hpp"
#endif
#endif

namespace Gdn2Forward {
// Structural views consumed by the unchanged KDA/CATLASS backend helpers.
struct StateTiling {
    int64_t batch, seqlen, kNumHead, vNumHead, kHeadDim, vHeadDim, chunkSize;
    bool useInitialState, storeFinalState;
    int64_t isVariedLen, shapeBatch, tokenBatch;
    int64_t vWorkspaceOffset, vUpdateWorkspaceOffset, kDecayWorkspaceOffset;
    int64_t hWorkspaceOffset, numSeqWorkspaceOffset, numChunksWorkspaceOffset;
};
struct OutputTiling {
    uint32_t batch, seqNum, seqlen, qHeadNum, vHeadNum;
    uint32_t kHeadDim, vHeadDim, chunkSize, totalChunks, outputUsedCoreNum;
    float scale;
    bool hasInitialState, isVarLen;
    uint64_t outputScratchOffset;
};

template <typename DataT, bool USE_EXP2, typename Tiling>
__aicore__ inline void RunBackend(const Gdn2Prepare::PrepareKernelArgs &a,
    GM_ADDR initial, GM_ADDR cu, GM_ADDR ci, GM_ADDR output,
    GM_ADDR finalState, GM_ADDR vNew, GM_ADDR h, const Tiling &t)
{
    const StateTiling state{
        t.isVarLen ? t.seqNum : t.batch, t.seqLen, t.valueHeadNum, t.valueHeadNum,
        t.headDim, t.headDim, 64, t.hasInitialState, true, t.isVarLen ? 1 : 0,
        t.batch, t.isVarLen ? t.seqNum : 1,
        static_cast<int64_t>(t.vWork), static_cast<int64_t>(t.vUpdate),
        static_cast<int64_t>(t.kDecay), static_cast<int64_t>(t.hWork),
        static_cast<int64_t>(t.numSeq), static_cast<int64_t>(t.numChunks)};
    {
        using Kernel = Catlass::Gemm::Kernel::GDNFwdHKernel<DataT, float, float, float,
            Catlass::Gemm::Kernel::GDNFwdHTileShapes128, true, false, USE_EXP2>;
        Kernel op;
        op.InitFromData(a.kg, a.w, a.u, a.gk, a.gk, initial, cu, ci,
            h, vNew, finalState, state, a.workspace + t.fwdHBase);
        op.Process();
    }
    AscendC::SyncAll<false>();
    if (t.stopStage == 10) return;
    const OutputTiling out{t.batch, t.seqNum, t.seqLen, t.qkHeadNum, t.valueHeadNum,
        t.headDim, t.headDim, 64, t.totalChunks, t.usedCoreNum, t.scale,
        t.hasInitialState, t.isVarLen, t.outputScratch};
    AscendC::TPipe pipe;
    KdaFinalize::RunChunkKdaOutput<DataT, float, float>(a.q, a.k, a.v, a.gk,
        nullptr, initial, cu, ci, a.qgScaled, a.aqk, vNew, h, output,
        a.workspace, out, pipe);
}
} // namespace Gdn2Forward
