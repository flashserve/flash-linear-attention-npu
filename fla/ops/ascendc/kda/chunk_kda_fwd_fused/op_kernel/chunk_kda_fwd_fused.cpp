#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define KDA_COMPILE_CHUNK32_FUSED 1
#include "arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32.h"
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
    GM_ADDR h, GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd,
    GM_ADDR beta_eff, GM_ADDR workspace, GM_ADDR tiling)
{
#if KDA_COMPILE_CHUNK32_FUSED
    const __gm__ KdaFd32TilingData *td = reinterpret_cast<const __gm__ KdaFd32TilingData *>(tiling);
    uint64_t nChunks = td->nChunks;
    uint64_t seqLen = td->seqLen;
    uint64_t seqBegin = 0;
    uint64_t chunkBegin = 0;
    if (td->varlenMode != 0) {
        const uint32_t seq = get_block_idx() / td->hvNumReal;
        seqBegin = td->cuData[seq];
        const uint64_t seqEnd = td->cuData[seq + 1];
        seqLen = seqEnd - seqBegin;
        nChunks = (seqLen + tokens_per_group - 1) / tokens_per_group;
        for (uint32_t i = 0; i < seq; ++i) {
            chunkBegin += (td->cuData[i + 1] - td->cuData[i] + chunk_size - 1) / chunk_size;
        }
    }
    if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        const uint64_t taskHead = get_block_idx() % td->hvNumReal;
        const uint64_t valueHead = td->varlenMode == 0 ? get_block_idx() : taskHead;
        const uint64_t queryHead = taskHead / td->qkGroup +
            (td->varlenMode == 0 ? (get_block_idx() / td->hvNumReal) * (td->hvNumReal / td->qkGroup) : 0);
#if defined(__DAV_C310_CUBE__)
        KdaScheduled::RunScheduledAic(nChunks, seqLen, seqBegin, td->seqLen, valueHead, td->scaleBf16, td->gateScaleBits, a_log,
            q, k, v, g, beta, dt_bias, attn_out, workspace, aqk, akk, gk, qg, kg, v_new, h,
            q_hat, k_hat, q_rstd, k_rstd, beta_eff);
#elif defined(__DAV_C310_VEC__)
        KdaScheduled::RunScheduledAiv(nChunks, seqLen, seqBegin, chunkBegin, td->seqLen,
            valueHead, queryHead, td->hvNumReal, td->qkGroup, td->gateFlags, td->exportSavedValues,
            td->scaleBf16, td->gateScaleBits, a_log,
            q, k, v, g, beta, dt_bias, attn_out, workspace, aqk, akk, gk, qg, kg, v_new, h,
            q_hat, k_hat, q_rstd, k_rstd, beta_eff, initial_state, final_state,
            td->hasInitialState, td->outputFinalState);
#endif
    } else if (TILING_KEY_IS(0)) {
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
        KdaForward::Chunk32::Run(
            q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
            nullptr, attn_out, final_state, gk, aqk, akk, nullptr, nullptr,
            qg, kg, v_new, h, nullptr, nullptr,
            workspace, tiling);
    }
#endif
}

#undef KDA_COMPILE_CHUNK32_FUSED
