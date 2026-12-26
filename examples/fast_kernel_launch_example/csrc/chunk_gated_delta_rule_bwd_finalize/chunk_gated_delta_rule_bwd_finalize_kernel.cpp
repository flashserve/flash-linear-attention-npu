#include "kernel_operator.h"
#if defined(TORCH_MODE) && !defined(__NPU_ARCH__)
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/chunk_gated_delta_rule_bwd_finalize_struct.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#ifndef TORCH_MODE
#include "lib/matmul_intf.h"
#endif
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch22/chunk_gated_delta_rule_bwd_finalize_a2.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch92/chunk_gated_delta_rule_bwd_finalize_cube.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch92/chunk_gated_delta_rule_bwd_finalize_vector.h"
#else
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch35/chunk_gated_delta_rule_bwd_finalize_struct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch35/chunk_gated_delta_rule_bwd_finalize_cube.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch35/chunk_gated_delta_rule_bwd_finalize_vector.h"
#endif

namespace GDN {

template <int DTYPE>
struct DTypeTraits;

template <>
struct DTypeTraits<TPL_BF16> { using type = bfloat16_t; };
template <>
struct DTypeTraits<TPL_FP32> { using type = float; };

} // namespace GDN

#if defined(TORCH_MODE) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201))
template <int D_T_Q, int D_T_G, bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2,
          bool ENABLE_MHA_OWNER>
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
#ifdef TORCH_MODE
    GM_ADDR workspace, GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData tilingData)
{
    AscendC::SetSysWorkspaceForce(workspace);
#else
    GM_ADDR workspace, GM_ADDR tiling)
{
#endif
    // Execute full Stage 0--15. Non-output cross-core intermediates reuse
    // workspace regions by lifetime, and only dq/dk/dv/dbeta/dg are returned.
    AscendC::AscendCUtils::SetOverflow(1);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }

#if defined(TORCH_MODE)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    REGISTER_TILING_DEFAULT(GDN::FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(GDN::FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    REGISTER_TILING_DEFAULT(GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

    using QType = typename GDN::DTypeTraits<D_T_Q>::type;
#if defined(TORCH_MODE) && !defined(__NPU_ARCH__)
    // The host compiler only needs the launch signature.
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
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
#else
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    constexpr int64_t workspaceBufferCount = GDN::FinalizeArch92::WORKSPACE_BUFFER_COUNT;
    constexpr int64_t workspaceVectorElems = GDN::FinalizeArch92::VECTOR_ELEMS;
    constexpr int64_t gvaAccCoreBytes = GDN::FinalizeArch92::GVA_ACC_CORE_BYTES;
#else
    constexpr int64_t workspaceBufferCount = GDN::WORKSPACE_BUFFER_COUNT_8;
    constexpr int64_t workspaceVectorElems = GDN::WORKSPACE_VECTOR_ELEMS;
    constexpr int64_t gvaAccCoreBytes = GDN::GVA_ACC_CORE_BYTES;
#endif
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
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        GDN::FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeCube<QType> cube;
#else
        GDN::ChunkGatedDeltaRuleBwdFinalizeCube<QType> cube;
#endif
        // Reuse vb/dvb workspace regions for dkb/dkb_t after earlier consumers finish in Stage 9.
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
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        GDN::FinalizeArch92::ChunkGatedDeltaRuleBwdFinalizeVector<
#else
        GDN::ChunkGatedDeltaRuleBwdFinalizeVector<
#endif
            QType, GType, BetaType, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2> vec;
        // Cross-stage matrix and vector intermediates use dedicated workspace regions.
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
