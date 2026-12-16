#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define KDA_COMPILE_CHUNK32_FUSED 1
#include "arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32.h"
namespace KdaExport {
#include "arch35/chunk_kda_fwd_fused/export/chunk_kda_fwd_32.h"
}
#if defined(__DAV_C310_CUBE__)
namespace KdaScheduled {
#include "scheduled/kda32_aic.cce"
}
#elif defined(__DAV_C310_VEC__)
namespace KdaScheduled {
#include "scheduled/kda32_aiv.cce"
}
#endif
#else
#define KDA_COMPILE_CHUNK32_FUSED 0
#endif

extern "C" __global__ __aicore__ void chunk_kda_fwd_fused(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR attn_out, GM_ADDR final_state,
    GM_ADDR aqk, GM_ADDR akk, GM_ADDR gk, GM_ADDR qg, GM_ADDR kg, GM_ADDR v_new,
    GM_ADDR h, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // Match the multi-key contract used by the original three-stage forward:
    // key 0 uses the default task type, while key 1 must also be declared.
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
#if KDA_COMPILE_CHUNK32_FUSED
    if (TILING_KEY_IS(0)) {
        KdaForward::Chunk32::Run(
            q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
            nullptr, attn_out, final_state, gk, aqk, akk, nullptr, nullptr,
            qg, kg, v_new, h, nullptr, nullptr,
            workspace, tiling);
    } else if (TILING_KEY_IS(1)) {
        const __gm__ KdaFd32TilingData *td = reinterpret_cast<const __gm__ KdaFd32TilingData *>(tiling);
        const bool denseScheduled = td->varlenMode == 0 && td->gateFlags == 0 &&
            td->seqLen % tokens_per_group == 0 && td->qkGroup == 1 &&
            td->taskCount == td->hvNumReal && td->outTokenMajor == 1 &&
            !td->hasInitialState && !td->outputFinalState;
        if (denseScheduled) {
#if defined(__DAV_C310_CUBE__)
            KdaScheduled::RunScheduledAic(td->nChunks, td->scaleBf16, td->gateScaleBits, a_log,
                q, k, v, g, beta, dt_bias, attn_out, workspace, aqk, akk, gk, qg, kg, v_new, h);
#elif defined(__DAV_C310_VEC__)
            KdaScheduled::RunScheduledAiv(td->nChunks, td->hvNumReal, td->scaleBf16, td->gateScaleBits, a_log,
                q, k, v, g, beta, dt_bias, attn_out, workspace, aqk, akk, gk, qg, kg, v_new, h);
#endif
        } else {
            KdaExport::KdaForward::Chunk32::Run(
                q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
                nullptr, attn_out, final_state, gk, aqk, akk, nullptr, nullptr,
                qg, kg, v_new, h, nullptr, nullptr,
                workspace, tiling);
        }
    }
#endif
}

#undef KDA_COMPILE_CHUNK32_FUSED
