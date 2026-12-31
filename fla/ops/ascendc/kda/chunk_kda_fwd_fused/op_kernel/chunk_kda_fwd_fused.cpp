#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define KDA_COMPILE_CHUNK32_FUSED 1
#include "arch35/chunk_kda_fwd_32.h"
#else
#define KDA_COMPILE_CHUNK32_FUSED 0
#endif

#ifndef FLA_DIRECT_LAUNCH
extern "C" __global__ __aicore__ void chunk_kda_fwd_fused(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR attn_out, GM_ADDR final_state,
    GM_ADDR aqk, GM_ADDR akk, GM_ADDR gk, GM_ADDR qg, GM_ADDR kg, GM_ADDR v_new,
    GM_ADDR h, GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd,
    GM_ADDR beta_eff, GM_ADDR workspace, GM_ADDR tiling)
{
#if KDA_COMPILE_CHUNK32_FUSED
    if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        const KdaForward::Chunk32::ExportBuffers exports{
            aqk, akk, gk, qg, kg, v_new, h, q_hat, k_hat, q_rstd, k_rstd, beta_eff};
        KdaForward::Chunk32::Run<true>(q, k, v, g, beta, a_log, dt_bias, initial_state,
                                      cu_seqlens, attn_out, final_state, exports, tiling);
    } else if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
        const KdaForward::Chunk32::ExportBuffers scores{aqk, akk};
        KdaForward::Chunk32::Run<false, true>(q, k, v, g, beta, a_log, dt_bias, initial_state,
                                       cu_seqlens, attn_out, final_state, scores, tiling);
    } else if (TILING_KEY_IS(0)) {
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
        KdaForward::Chunk32::Run<false>(q, k, v, g, beta, a_log, dt_bias, initial_state,
                                       cu_seqlens, attn_out, final_state, {}, tiling);
    }
#endif
}

#endif

#undef KDA_COMPILE_CHUNK32_FUSED
