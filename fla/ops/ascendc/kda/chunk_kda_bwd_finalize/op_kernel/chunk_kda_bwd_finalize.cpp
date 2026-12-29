/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "kernel_operator.h"
// CANN uses this declaration in the generated MIX wrapper.
#include "lib/matmul_intf.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/chunk_kda_bwd_finalize_cube.h"
#include "arch92/chunk_kda_bwd_finalize_vector.h"

namespace KDA {
__aicore__ inline ChunkKdaBwdFinalizeTilingData LoadChunkKdaBwdFinalizeTiling(GM_ADDR tiling)
{
    ChunkKdaBwdFinalizeTilingData out{};
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&out);
    constexpr uint32_t words = sizeof(ChunkKdaBwdFinalizeTilingData) / 4U;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4U, &w, 4U);
    }
    return out;
}

__aicore__ inline void ChunkKdaBwdFinalizeDispatch(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias,
    GM_ADDR userWorkspace, const ChunkKdaBwdFinalizeTilingData &tilingData)
{
    if ASCEND_IS_AIC {
        KDA::Arch92::CubeContext ctx;
        KDA::Arch92::CubeInit(ctx, v, akk, vNew, h, dh, dvScan,
            cuSeqlens, chunkIndices, userWorkspace, &tilingData);
        KDA::Arch92::CubeProcess(ctx);
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        KDA::Arch92::VectorContext ctx;
        KDA::Arch92::VectorInit(ctx, q, k, v, gk, beta, h, dh,
            dAqk, dqRaw, qRstd, dq, dv, kRstd, dk, dBeta,
            rawG, aLog, dtBias, dG, cuSeqlens, chunkIndices,
            userWorkspace, &tilingData, &pipe);
        KDA::Arch92::VectorProcess(ctx);
    }
    AscendC::SyncAll<true>();
    if ASCEND_IS_AIV {
        KDA::Arch92::FinalizeStage12(userWorkspace, dALog, dDtBias, tilingData);
    }
}
} // namespace KDA

#ifndef FLA_DIRECT_LAUNCH
extern "C" __global__ __aicore__ void chunk_kda_bwd_finalize(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(KDA::ChunkKdaBwdFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(KDA::ChunkKdaBwdFinalizeTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    if (TILING_KEY_IS(1) || TILING_KEY_IS(2) || TILING_KEY_IS(3) || TILING_KEY_IS(4)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_1);
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_1);
        KERNEL_TASK_TYPE(3, KERNEL_TYPE_MIX_AIC_1_1);
        KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_1);
        GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
        KDA::ChunkKdaBwdFinalizeDispatch(
            q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
            dvScan, dAqk, dqRaw, qRstd, kRstd, cuSeqlens, chunkIndices,
            dq, dk, dv, dBeta, dG, dALog, dDtBias, userWorkspace, tilingData);
    }
}
#endif

#elif !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 3510)
#include "arch22/chunk_kda_bwd_finalize.h"

namespace KDA {
__aicore__ inline KDA::Arch22::FinalizeTilingData LoadChunkKdaBwdFinalizeArch22Tiling(GM_ADDR tiling)
{
    KDA::Arch22::FinalizeTilingData out{};
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&out);
    constexpr uint32_t words = sizeof(KDA::Arch22::FinalizeTilingData) / 4U;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4U, &w, 4U);
    }
    return out;
}

template <bool HAS_QK_L2_NORM, typename BetaT>
__aicore__ inline void ChunkKdaBwdFinalizeArch22Dispatch(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias,
    GM_ADDR userWorkspace, const KDA::Arch22::FinalizeTilingData &t)
{
    KDA::Arch22::FinalizeTailArgs tail{
        reinterpret_cast<uint64_t>(rawG), reinterpret_cast<uint64_t>(aLog),
        reinterpret_cast<uint64_t>(dtBias), reinterpret_cast<uint64_t>(kRstd),
        reinterpret_cast<uint64_t>(dk), reinterpret_cast<uint64_t>(dG),
        reinterpret_cast<uint64_t>(dBeta), reinterpret_cast<uint64_t>(userWorkspace + t.partialOffset),
        reinterpret_cast<uint64_t>(dALog), reinterpret_cast<uint64_t>(dDtBias),
        t.lowerBound, t.betaMode};
    KDA::Arch22::RunFinalize<HAS_QK_L2_NORM, BetaT>(
        k, v, gk, akk, vNew, h, dh, dvScan, beta, dv, q, dqRaw,
        t.scale, dAqk, dq, qRstd, cuSeqlens, chunkIndices,
        userWorkspace, nullptr, nullptr, t, tail);
}
} // namespace KDA

#ifndef FLA_DIRECT_LAUNCH
extern "C" __global__ __aicore__ void chunk_kda_bwd_finalize(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(KDA::Arch22::FinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(KDA::Arch22::FinalizeTilingData, t, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (TILING_KEY_IS(101)) {
        KDA::ChunkKdaBwdFinalizeArch22Dispatch<false, DTYPE_BETA>(
            q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
            dvScan, dAqk, dqRaw, qRstd, kRstd, cuSeqlens, chunkIndices,
            dq, dk, dv, dBeta, dG, dALog, dDtBias, userWorkspace, t);
    } else if (TILING_KEY_IS(102)) {
        KDA::ChunkKdaBwdFinalizeArch22Dispatch<true, DTYPE_BETA>(
            q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
            dvScan, dAqk, dqRaw, qRstd, kRstd, cuSeqlens, chunkIndices,
            dq, dk, dv, dBeta, dG, dALog, dDtBias, userWorkspace, t);
    }
}
#endif
#else

#include "chunk_kda_bwd_finalize_struct.h"
#include "arch35/chunk_kda_bwd_finalize_cube.h"
#include "arch35/chunk_kda_bwd_finalize_vector.h"

namespace KDA {

__aicore__ inline ChunkKdaBwdFinalizeTilingData LoadChunkKdaBwdFinalizeTiling(GM_ADDR tiling)
{
    ChunkKdaBwdFinalizeTilingData out{};
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&out);
    constexpr uint32_t words = sizeof(ChunkKdaBwdFinalizeTilingData) / 4U;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4U, &w, 4U);
    }
    return out;
}

__aicore__ inline void ChunkKdaBwdFinalizeImpl(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR akk,
    GM_ADDR vNew, GM_ADDR h, GM_ADDR dh, GM_ADDR dvScan,
    GM_ADDR dAqk, GM_ADDR dqRaw, GM_ADDR qRstd, GM_ADDR dq, GM_ADDR dv,
    GM_ADDR kRstd, GM_ADDR dk, GM_ADDR dBeta,
    GM_ADDR rawG, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR dG,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR workspace,
    const ChunkKdaBwdFinalizeTilingData *tiling)
{
    if ASCEND_IS_AIC {
        ChunkKdaBwdFinalizeCubeStage10 cube;
        cube.Init(v, akk, vNew, h, dh, dvScan, cuSeqlens, chunkIndices, workspace, tiling);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        ChunkKdaBwdFinalizeVectorStage12 vector;
        vector.Init(q, k, v, gk, beta, h, dh, dAqk, dqRaw, qRstd, dq, dv,
                    kRstd, dk, dBeta, rawG, aLog, dtBias, dG,
                    cuSeqlens, chunkIndices, workspace, tiling, &pipe);
        vector.Process();
    }
}

__aicore__ inline void ChunkKdaBwdFinalizeDispatch(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias,
    GM_ADDR userWorkspace, const ChunkKdaBwdFinalizeTilingData &tilingData)
{
    ChunkKdaBwdFinalizeImpl(
        q, k, v, gk, beta, akk, vNew, h, dh, dvScan,
        dAqk, dqRaw, qRstd, dq, dv, kRstd, dk, dBeta,
        rawG, aLog, dtBias, dG, cuSeqlens, chunkIndices, userWorkspace, &tilingData);
    AscendC::SyncAll<true>();
    if ASCEND_IS_AIV {
        FinalizeStage12(userWorkspace, dALog, dDtBias, tilingData);
    }
}

} // namespace KDA

#ifndef FLA_DIRECT_LAUNCH
extern "C" __global__ __aicore__ void chunk_kda_bwd_finalize(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(KDA::ChunkKdaBwdFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(KDA::ChunkKdaBwdFinalizeTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (TILING_KEY_IS(1) || TILING_KEY_IS(2) || TILING_KEY_IS(3) || TILING_KEY_IS(4)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
        KDA::ChunkKdaBwdFinalizeDispatch(
            q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
            dvScan, dAqk, dqRaw, qRstd, kRstd, cuSeqlens, chunkIndices,
            dq, dk, dv, dBeta, dG, dALog, dDtBias, userWorkspace, tilingData);
    }
}
#endif

#endif
