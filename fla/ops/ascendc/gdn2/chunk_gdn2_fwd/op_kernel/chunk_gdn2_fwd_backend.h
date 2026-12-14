/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once
#include "kernel_utils/compat/ascend950_fixpipe.h"
#include "../../chunk_gdn2_fwd_prepare/op_kernel/chunk_gdn2_fwd_prepare_struct.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#if __has_include("../../../kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h")
#include "../../../gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_cube.h"
#include "../../../gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_vec.h"
#include "../../../kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#else
// CANN stages the source tree without the gdn/kda group directories.
#include "../../chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_cube.h"
#include "../../chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_vec.h"
#include "../../chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#endif
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#if __has_include("../../../kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h")
#include "../../../gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_cube.h"
#include "../../../gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_vec.h"
#include "../../../kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#else
#include "../../chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_cube.h"
#include "../../chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_vec.h"
#include "../../chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#endif
#endif

namespace Gdn2Forward {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 2201)
#if __NPU_ARCH__ == 2201
template <bool USE_EXP2, bool VK, bool STORE_FINAL = true, typename Tiling>
#else
template <bool USE_EXP2, bool VK, typename Tiling>
#endif
__aicore__ inline void RunMixedBackend(const Gdn2Prepare::PrepareKernelArgs &a, __gm__ const int64_t *bounds,
    GM_ADDR initial, GM_ADDR cu, GM_ADDR ci, GM_ADDR output,
    GM_ADDR finalState, GM_ADDR vNew, GM_ADDR h, const Tiling &t)
{
    // In-kernel device helpers only: no launch and no secondary executor.
#if __NPU_ARCH__ == 2201
    using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::KEY_GK, USE_EXP2, true, STORE_FINAL>;
#else
    using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::KEY_GK, USE_EXP2, true, true>;
#endif
    GDN::FwdHKernelArgs state{};
    state.k = a.kg;
    state.w = a.w;
    state.u = a.u;
    state.gk = a.gk;
    state.initialState = initial;
    state.cuSeqlens = cu;
    state.chunkIndices = ci;
    state.h = h;
    state.vNew = vNew;
    state.finalState = finalState;
    state.workspace = a.workspace;
    state.tiling.batch = t.isVarLen ? t.seqNum : t.batch;
    state.tiling.seqlen = t.seqLen;
    state.tiling.kNumHead = t.valueHeadNum;
    state.tiling.vNumHead = t.valueHeadNum;
    state.tiling.kHeadDim = state.tiling.vHeadDim = 128;
    state.tiling.chunkSize = 64;
    state.tiling.coreBoundCount = t.coreBoundCount <= GDN::FWD_H_MAX_CORE_BOUNDS ? t.coreBoundCount : 0;
    state.tiling.coreBoundsGm = bounds;
    state.tiling.useInitialState = t.hasInitialState;
    state.tiling.storeFinalState = (t.outputMask & 2U) != 0;
    state.tiling.isVariedLen = t.isVarLen;
    state.tiling.shapeBatch = t.batch;
    state.tiling.tokenBatch = t.isVarLen ? t.seqNum : 1;
#if __NPU_ARCH__ == 2201
    state.tiling.vWorkspaceOffset = t.vWork;
    state.tiling.hWorkspaceOffset = t.hWork;
#endif
    state.tiling.vUpdateWorkspaceOffset = t.vUpdate;
    state.tiling.kDecayWorkspaceOffset = t.kDecay;
    if ASCEND_IS_AIC {
        if (t.hasInitialState || state.tiling.storeFinalState || t.seqLen > 64) {
#if __NPU_ARCH__ == 2201
            AscendC::TPipe pipe;
            GDN::ChunkFwdHCubeArch22<Policy, VK> cube;
#else
            GDN::ChunkFwdHCubeArch35<Policy, VK> cube;
#endif
            cube.Init(state);
            cube.Process();
        }
    }
    if ASCEND_IS_AIV {
#if __NPU_ARCH__ == 2201
        AscendC::TPipe pipe;
        GDN::ChunkFwdHVecArch22<float, Policy, VK> vec;
#else
        GDN::ChunkFwdHVecArch35<float, Policy, VK> vec;
#endif
        vec.Init(state);
        vec.Process();
    }
    // FwdH owns contiguous head chains. Finalize redistributes chunks,
    // so even an idle core must synchronize before reusing the local arenas.
    AscendC::SyncAll<false>();
    if (t.stopStage == 10) return;
    KdaFinalize::FinalizeArgs out{};
    out.qgScaled = a.qgScaled;
    out.aqk = a.aqk;
    out.vNew = vNew;
    out.h = h;
    out.cuSeqlens = cu;
    out.chunkIndices = ci;
    out.attnOut = output;
    const uint64_t chunks = t.isVarLen ? t.totalChunks :
        static_cast<uint64_t>(t.batch) * t.totalChunks;
    out.tiling = {t.batch, t.seqNum, t.seqLen, t.valueHeadNum, t.totalChunks,
                  t.usedCoreNum, chunks < t.usedCoreNum ? 1U : t.valueHeadNum,
                  t.isVarLen, true, VK};
#if __NPU_ARCH__ == 2201
    // Like the stand-alone arch22 finalizer, never require an AIV mover.
    KdaFinalize::RunFinalize<false, VK, true>(out);
#else
    if (chunks / t.usedCoreNum >= (t.isVarLen ? 8U : 4U)) {
        KdaFinalize::RunFinalize<true, VK, true>(out);
    } else {
        KdaFinalize::RunFinalize<false, VK, true>(out);
    }
#endif
}
#endif

template <bool USE_EXP2, typename Tiling>
__aicore__ inline void RunBackend(const Gdn2Prepare::PrepareKernelArgs &a, __gm__ const int64_t *bounds,
    GM_ADDR initial, GM_ADDR cu, GM_ADDR ci, GM_ADDR output,
    GM_ADDR finalState, GM_ADDR vNew, GM_ADDR h, const Tiling &t)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if ((t.outputMask & 4U) != 0) {
        RunMixedBackend<USE_EXP2, true>(a, bounds, initial, cu, ci, output, finalState, vNew, h, t);
    } else {
        RunMixedBackend<USE_EXP2, false>(a, bounds, initial, cu, ci, output, finalState, vNew, h, t);
    }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    // Arch22 eliminates the final state update at compile time. Never
    // instantiate STORE_FINAL=true for an empty final state descriptor.
    if ((t.outputMask & 4U) != 0) {
        if ((t.outputMask & 2U) != 0) {
            RunMixedBackend<USE_EXP2, true, true>(a, bounds, initial, cu, ci, output, finalState, vNew, h, t);
        } else {
            RunMixedBackend<USE_EXP2, true, false>(a, bounds, initial, cu, ci, output, finalState, vNew, h, t);
        }
    } else if ((t.outputMask & 2U) != 0) {
        RunMixedBackend<USE_EXP2, false, true>(a, bounds, initial, cu, ci, output, finalState, vNew, h, t);
    } else {
        RunMixedBackend<USE_EXP2, false, false>(a, bounds, initial, cu, ci, output, finalState, vNew, h, t);
    }
#endif
}
} // namespace Gdn2Forward
