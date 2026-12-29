#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#ifndef TORCH_MODE
#include "lib/matmul_intf.h"
#endif
#include "arch22/chunk_gated_delta_rule_bwd_finalize_a2.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/chunk_gated_delta_rule_bwd_finalize_cube.h"
#include "arch92/chunk_gated_delta_rule_bwd_finalize_vector.h"
#else
#include "arch35/chunk_gated_delta_rule_bwd_finalize_struct.h"
#include "arch35/chunk_gated_delta_rule_bwd_finalize_cube.h"
#include "arch35/chunk_gated_delta_rule_bwd_finalize_vector.h"
#endif

namespace GDN {

template <int DTYPE>
struct DTypeTraits;

template <>
struct DTypeTraits<TPL_BF16> { using type = bfloat16_t; };
template <>
struct DTypeTraits<TPL_FP32> { using type = float; };

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
template <uint32_t CG, typename QType, typename GType,
          bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2>
__aicore__ inline void RunArch92Finalize(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR vNew, GM_ADDR dO, GM_ADDR du,
    GM_ADDR g, GM_ADDR beta, GM_ADDR h, GM_ADDR dh, GM_ADDR a,
    GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaRaw,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR dq, GM_ADDR dk,
    GM_ADDR dv, GM_ADDR dbeta, GM_ADDR dg, GM_ADDR userWorkspace,
    const FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeTilingData &t)
{
    using P = FinalizeArch92::FinalizePolicy<CG>;
    const int64_t regionBytes = static_cast<int64_t>(AscendC::GetBlockNum()) *
        P::WORKSPACE_BUFFER_COUNT * P::VECTOR_BYTES;
    // Region aliases: kbg/doG, vb/dkb, dq, dvb/dkbT, dA0, dk0, ds.
    GM_ADDR regions[P::WORKSPACE_REGION_COUNT];
    for (uint32_t i = 0; i < P::WORKSPACE_REGION_COUNT; ++i) {
        regions[i] = userWorkspace + i * regionBytes;
    }
    const bool split = FinalizeArch92::IsSplitGva(t);
    GM_ADDR partialQ = userWorkspace + P::WORKSPACE_REGION_COUNT * regionBytes;
    GM_ADDR partialK = split ? partialQ + t.taskNum * P::VECTOR_BYTES : nullptr;
    if ASCEND_IS_AIC {
        FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeCube<QType, CG> cube;
        cube.Init(q, k, vNew, dO, du, h, dh, a, regions[0], regions[1], regions[4],
            regions[2], regions[1], regions[3], regions[6], regions[0], regions[5], regions[5],
            cuSeqlens, chunkIndices, &t);
        cube.Process();
    } else {
        AscendC::TPipe pipe;
        FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeVector<
            QType, GType, GType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, CG> vec;
        vec.Init(q, k, v, vNew, dO, g, beta, h, dh, qRstd, kRstd, dq, dk, dg,
            cuSeqlens, chunkIndices, regions[0], regions[1], regions[3], regions[4],
            regions[1], regions[3], regions[0], betaRaw, dbeta, regions[6], regions[2], dv,
            regions[5], regions[5], partialQ, partialK, &t, &pipe);
        vec.Process();
    }
    if (split) {
        // One final AIV-only barrier, after every producer has completed MTE3.
        // Downward flag 14 is unused by FinalizeCvFlag; all launched AIVs participate.
        AscendC::SyncAll<true>();
        if ASCEND_IS_AIV {
            FinalizeArch92::ReduceSplitGva<QType, USE_QK_L2NORM>(
                q, k, qRstd, kRstd, dq, dk, partialQ, partialK, cuSeqlens, chunkIndices, t);
        }
    }
}
#endif

} // namespace GDN

namespace GDN {
template <typename T>
__aicore__ inline T LoadGdnBwdFinalizeTilingFromGm(GM_ADDR tiling)
{
    T out{};
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&out);
    constexpr uint32_t words = sizeof(T) / 4U;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4U, &w, 4U);
    }
    return out;
}

template <int D_T_Q, int D_T_G, bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2,
          bool ENABLE_MHA_OWNER = false>
__aicore__ inline void ChunkGatedDeltaRuleBwdFinalizeDispatch(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR v_new, GM_ADDR dO, GM_ADDR du,
    GM_ADDR g, GM_ADDR beta, GM_ADDR h, GM_ADDR dh, GM_ADDR A,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_raw,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dbeta, GM_ADDR dg,
    GM_ADDR userWorkspace, GM_ADDR tiling)
{
    using QType = typename DTypeTraits<D_T_Q>::type;
    using GType = typename DTypeTraits<D_T_G>::type;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    const auto tilingData = LoadGdnBwdFinalizeTilingFromGm<ChunkGatedDeltaRuleBwdFinalizeTilingData>(tiling);
    if constexpr (ENABLE_MHA_OWNER) {
        A2FinalizeDispatch<QType, GType, 128, 64, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, true>(
            q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
            cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
    } else {
        if (tilingData.chunkSize == 64) {
            if (tilingData.V == 128) {
                A2FinalizeDispatch<QType, GType, 128, 64, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, false>(
                    q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
                    cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
            } else {
                A2FinalizeDispatch<QType, GType, 256, 64, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, false>(
                    q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
                    cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
            }
        } else {
            if (tilingData.V == 128) {
                A2FinalizeDispatch<QType, GType, 128, 128, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, false>(
                    q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
                    cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
            } else {
                A2FinalizeDispatch<QType, GType, 256, 128, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, false>(
                    q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
                    cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
            }
        }
    }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    const auto tilingData = LoadGdnBwdFinalizeTilingFromGm<FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeTilingData>(tiling);
    if (tilingData.taskGroupSize == 1) {
        RunArch92Finalize<1, QType, GType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2>(
            q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
            cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
    } else if (tilingData.taskGroupSize == 2) {
        RunArch92Finalize<2, QType, GType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2>(
            q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
            cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
    } else {
        RunArch92Finalize<3, QType, GType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2>(
            q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
            cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
    }
#else
    const auto tilingData = LoadGdnBwdFinalizeTilingFromGm<ChunkGatedDeltaRuleBwdFinalizeTilingData>(tiling);
    constexpr int64_t workspaceBufferCount = WORKSPACE_BUFFER_COUNT_8;
    constexpr int64_t workspaceVectorElems = WORKSPACE_VECTOR_ELEMS;
    constexpr int64_t gvaAccCoreBytes = GVA_ACC_CORE_BYTES;
    const int64_t workspaceRegionBytes = static_cast<int64_t>(AscendC::GetBlockNum()) *
        workspaceBufferCount * workspaceVectorElems * sizeof(QType);
    GM_ADDR kbgDoGWorkspace = userWorkspace;
    GM_ADDR vbDkbWorkspace = userWorkspace + workspaceRegionBytes;
    GM_ADDR dqStage12Workspace = userWorkspace + 2 * workspaceRegionBytes;
    GM_ADDR dvbDkbTWorkspace = userWorkspace + 3 * workspaceRegionBytes;
    GM_ADDR dA0Workspace = userWorkspace + 4 * workspaceRegionBytes;
    GM_ADDR dk0Workspace = userWorkspace + 5 * workspaceRegionBytes;
    GM_ADDR dsWorkspace = userWorkspace + 6 * workspaceRegionBytes;
    if ASCEND_IS_AIC {
        ChunkGatedDeltaRuleBwdFinalizeCube<QType> cube;
        cube.Init(q, k, v_new, dO, du, h, dh, A,
                  kbgDoGWorkspace, vbDkbWorkspace, dA0Workspace,
                  dqStage12Workspace, vbDkbWorkspace, dvbDkbTWorkspace,
                  dsWorkspace, kbgDoGWorkspace, dk0Workspace, dk0Workspace,
                  cu_seqlens, chunk_indices, &tilingData);
        cube.Process();
    } else {
        AscendC::TPipe pipe;
        ChunkGatedDeltaRuleBwdFinalizeVector<
            QType, GType, GType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2> vec;
        vec.Init(q, k, v, v_new, dO, g, beta, h, dh,
                 q_rstd, k_rstd, dq, dk, dg, cu_seqlens, chunk_indices,
                 kbgDoGWorkspace, vbDkbWorkspace, dvbDkbTWorkspace, dA0Workspace,
                 vbDkbWorkspace, dvbDkbTWorkspace, kbgDoGWorkspace,
                 beta_raw, dbeta, dsWorkspace, dqStage12Workspace, dv,
                 dk0Workspace, dk0Workspace, &tilingData, &pipe);
        if (tilingData.headRatio > 4) {
            GM_ADDR ws0 = userWorkspace + 7 * workspaceRegionBytes;
            GM_ADDR ws1 = ws0 + static_cast<int64_t>(AscendC::GetBlockNum()) * gvaAccCoreBytes;
            vec.SetGvaAccumulators(ws0, ws1);
        }
        vec.Process();
    }
#endif
}
} // namespace GDN

#if !defined(TORCH_MODE) && !defined(FLA_DIRECT_LAUNCH)
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
template <int D_T_Q, int D_T_G, bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2,
          bool ENABLE_MHA_OWNER = false>
#else
template <int D_T_Q, int D_T_G, bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2>
#endif
__global__ __aicore__ void chunk_gated_delta_rule_bwd_finalize(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR v_new, GM_ADDR dO, GM_ADDR du,
    GM_ADDR g, GM_ADDR beta, GM_ADDR h, GM_ADDR dh, GM_ADDR A,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_raw,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dbeta,
    GM_ADDR dg,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // 执行完整 Stage 0--15。非最终输出的跨核中间量按生命周期
    // 复用 workspace 区域，最终只返回 dq/dk/dv/dbeta/dg。
    AscendC::AscendCUtils::SetOverflow(1);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    REGISTER_TILING_DEFAULT(GDN::FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(GDN::FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    REGISTER_TILING_DEFAULT(GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

    using QType = typename GDN::DTypeTraits<D_T_Q>::type;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    using GType = typename GDN::DTypeTraits<D_T_G>::type;
    if constexpr (ENABLE_MHA_OWNER) {
        GDN::A2FinalizeDispatch<QType, GType, 128, 64, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, true>(
            q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
            cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData);
    } else {
    #define GDN_RUN_A2(V, BT) \
        GDN::A2FinalizeDispatch<QType, GType, V, BT, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, false>( \
            q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw, \
            cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData)
        if (tilingData.chunkSize == 64) {
            if (tilingData.V == 128) {
                GDN_RUN_A2(128, 64);
            } else {
                GDN_RUN_A2(256, 64);
            }
        } else {
            if (tilingData.V == 128) {
                GDN_RUN_A2(128, 128);
            } else {
                GDN_RUN_A2(256, 128);
            }
        }
    #undef GDN_RUN_A2
    }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    using GType = typename GDN::DTypeTraits<D_T_G>::type;
    #define GDN_RUN_ARCH92(CG) \
        GDN::RunArch92Finalize<CG, QType, GType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2>( \
            q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw, \
            cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tilingData)
    if (tilingData.taskGroupSize == 1) {
        GDN_RUN_ARCH92(1);
    } else if (tilingData.taskGroupSize == 2) {
        GDN_RUN_ARCH92(2);
    } else {
        GDN_RUN_ARCH92(3);
    }
    #undef GDN_RUN_ARCH92
#else
    constexpr int64_t workspaceBufferCount = GDN::WORKSPACE_BUFFER_COUNT_8;
    constexpr int64_t workspaceVectorElems = GDN::WORKSPACE_VECTOR_ELEMS;
    constexpr int64_t gvaAccCoreBytes = GDN::GVA_ACC_CORE_BYTES;
    const int64_t workspaceRegionBytes = static_cast<int64_t>(AscendC::GetBlockNum()) *
        workspaceBufferCount * workspaceVectorElems * sizeof(QType);
    // Workspace aliases follow the actual stage lifetimes. Some regions are
    // intentionally reused after the earlier producer has been consumed.
    GM_ADDR kbgDoGWorkspace = userWorkspace;             // S0 kbg -> S12 doG
    GM_ADDR vbDkbWorkspace = userWorkspace + workspaceRegionBytes; // S0 vb -> S12 dkb
    GM_ADDR dqStage12Workspace = userWorkspace + 2 * workspaceRegionBytes;
    GM_ADDR dvbDkbTWorkspace = userWorkspace + 3 * workspaceRegionBytes;
    GM_ADDR dA0Workspace = userWorkspace + 4 * workspaceRegionBytes;
    GM_ADDR dk0Workspace = userWorkspace + 5 * workspaceRegionBytes;
    GM_ADDR dsWorkspace = userWorkspace + 6 * workspaceRegionBytes;
    if ASCEND_IS_AIC {
        GDN::ChunkGatedDeltaRuleBwdFinalizeCube<QType> cube;
        // dkb/dkb_t 分别复用 vb/dvb 区；Stage 9 写入时旧语义已完成消费。
        cube.Init(q, k, v_new, dO, du, h, dh, A,
                  kbgDoGWorkspace, vbDkbWorkspace, dA0Workspace,
                  dqStage12Workspace, vbDkbWorkspace, dvbDkbTWorkspace,
                  dsWorkspace, kbgDoGWorkspace, dk0Workspace, dk0Workspace,
                  cu_seqlens, chunk_indices, &tilingData);
        cube.Process();
    } else {
        using GType = typename GDN::DTypeTraits<D_T_G>::type;
        using BetaType = GType;
        AscendC::TPipe pipe;
        GDN::ChunkGatedDeltaRuleBwdFinalizeVector<
            QType, GType, BetaType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2> vec;
        // 跨 stage 的矩阵/向量中间量使用独立 workspace 区域。
        vec.Init(q, k, v, v_new, dO, g, beta, h, dh,
                 q_rstd, k_rstd, dq, dk, dg, cu_seqlens, chunk_indices,
                 kbgDoGWorkspace, vbDkbWorkspace,
                 dvbDkbTWorkspace, dA0Workspace,
                 vbDkbWorkspace, dvbDkbTWorkspace,
                 kbgDoGWorkspace,
                 beta_raw, dbeta, dsWorkspace, dqStage12Workspace, dv,
                 dk0Workspace, dk0Workspace, &tilingData, &pipe);
        if (tilingData.headRatio > 4) {
            GM_ADDR ws0 = userWorkspace + 7 * workspaceRegionBytes;
            GM_ADDR ws1 = ws0 + static_cast<int64_t>(AscendC::GetBlockNum()) * gvaAccCoreBytes;
            vec.SetGvaAccumulators(ws0, ws1);
        }
        vec.Process();
    }
#endif
}
#endif
