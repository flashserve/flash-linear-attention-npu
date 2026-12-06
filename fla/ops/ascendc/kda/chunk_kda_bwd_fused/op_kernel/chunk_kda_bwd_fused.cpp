#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "chunk_kda_bwd_fused_tiling.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define KDA_BWD_FUSED_COMPILE 1
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#define SyncCV KdaBwdFusedAicSyncCV
#define Kernel KdaBwdFusedAicKernel
#include "chunk_kda_bwd_fused_aic_body.cce"
#undef Kernel
#undef SyncCV
#define SyncCV KdaBwdFusedAivSyncCV
#define Kernel KdaBwdFusedAivKernel
#include "chunk_kda_bwd_fused_aiv_body.cce"
#undef Kernel
#undef SyncCV
#else
#define KDA_BWD_FUSED_COMPILE 0
#endif

namespace {
template <typename KernelT>
__aicore__ inline void RunSide(
    KernelT &kernel, uint64_t seqLen, uint64_t chunkNum, uint64_t headNum,
    uint64_t scaleBits, uint64_t lowerBoundBits, uint64_t useBetaSigmoid, uint64_t useL2Norm, GM_ADDR aqk, GM_ADDR vNew, GM_ADDR dO, GM_ADDR h,
    GM_ADDR qgScaled, GM_ADDR kg, GM_ADDR gk, GM_ADDR q, GM_ADDR k,
    GM_ADDR v, GM_ADDR akk, GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog,
    GM_ADDR dtBias, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR db, GM_ADDR dg,
    GM_ADDR dA, GM_ADDR dBias)
{
    kernel.seqlen = seqLen;
    kernel.chunkNum = chunkNum;
    kernel.headNum = headNum;
    kernel.scale = *reinterpret_cast<float *>(&scaleBits);
    kernel.lowerBound = *reinterpret_cast<float *>(&lowerBoundBits);
    kernel.useBetaSigmoid = static_cast<uint32_t>(useBetaSigmoid);
    kernel.useL2Norm = static_cast<uint32_t>(useL2Norm);
    kernel.aqk_gm = reinterpret_cast<uint64_t>(aqk);
    kernel.vNew_gm = reinterpret_cast<uint64_t>(vNew);
    kernel.dO_gm = reinterpret_cast<uint64_t>(dO);
    kernel.h_gm = reinterpret_cast<uint64_t>(h);
    kernel.qg_scaled_gm = reinterpret_cast<uint64_t>(qgScaled);
    kernel.kg_gm = reinterpret_cast<uint64_t>(kg);
    kernel.gk_gm = reinterpret_cast<uint64_t>(gk);
    kernel.q_gm = reinterpret_cast<uint64_t>(q);
    kernel.k_gm = reinterpret_cast<uint64_t>(k);
    kernel.v_gm = reinterpret_cast<uint64_t>(v);
    kernel.akk_gm = reinterpret_cast<uint64_t>(akk);
    kernel.rawG_gm = reinterpret_cast<uint64_t>(rawG);
    kernel.beta_gm = reinterpret_cast<uint64_t>(beta);
    kernel.aLog_gm = reinterpret_cast<uint64_t>(aLog);
    kernel.dtBias_gm = reinterpret_cast<uint64_t>(dtBias);
    kernel.q_rstd_gm = reinterpret_cast<uint64_t>(qRstd);
    kernel.k_rstd_gm = reinterpret_cast<uint64_t>(kRstd);
    kernel.dq_gm = reinterpret_cast<uint64_t>(dq);
    kernel.dk_gm = reinterpret_cast<uint64_t>(dk);
    kernel.dv_gm = reinterpret_cast<uint64_t>(dv);
    kernel.db_gm = reinterpret_cast<uint64_t>(db);
    kernel.dg_gm = reinterpret_cast<uint64_t>(dg);
    kernel.dA_gm = reinterpret_cast<uint64_t>(dA);
    kernel.dBias_gm = reinterpret_cast<uint64_t>(dBias);
#ifdef __DAV_C310_VEC__
    AscendC::Duplicate(kernel.template KdaUB<bfloat16_t>(kernel.dhu_state, 16 * 1024),
                       static_cast<bfloat16_t>(0), 8192);
    if (kernel.dhu_state_auto_unroll_id_1 != kernel.dhu_state) {
        AscendC::Duplicate(kernel.template KdaUB<bfloat16_t>(kernel.dhu_state_auto_unroll_id_1, 16 * 1024),
                           static_cast<bfloat16_t>(0), 8192);
    }
    AscendC::Duplicate(kernel.template KdaUB<float>(kernel.gate_suffix_vec, 512), 0.0f, 128);
    AscendC::Duplicate(kernel.template KdaUB<float>(kernel.gate_suffix_vec_auto_unroll_id_1, 512), 0.0f, 128);
#endif
    kernel.Process(chunkNum / 2);
}
} // namespace

extern "C" __global__ __aicore__ void chunk_kda_bwd_fused(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR gk,
    GM_ADDR aqk, GM_ADDR akk, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR vNew, GM_ADDR h, GM_ADDR dO, GM_ADDR rawG, GM_ADDR aLog,
    GM_ADDR dtBias, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR db,
    GM_ADDR dg, GM_ADDR dA, GM_ADDR dBias, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::AscendCUtils::SetOverflow(1);
#ifndef __DAV_C310_VEC__
    AscendC::SetMMLayoutTransform(true);
#endif
    (void)workspace;
    REGISTER_TILING_DEFAULT(ChunkKdaBwdFusedTilingData);
    GET_TILING_DATA_WITH_STRUCT(ChunkKdaBwdFusedTilingData, tilingData, tiling);
#if KDA_BWD_FUSED_COMPILE
    const uint64_t scaleBits = tilingData.scale;
    const uint64_t lowerBoundBits = tilingData.lowerBound;
    if ASCEND_IS_AIC {
        KdaBwdFusedAicKernel kernel;
        RunSide(kernel, tilingData.seqLen, tilingData.chunkNum, tilingData.headNum,
                scaleBits, lowerBoundBits, tilingData.useBetaSigmoid, tilingData.useL2Norm, aqk, vNew, dO, h, qg, kg, gk, q, k, v, akk,
                rawG, beta, aLog, dtBias, qRstd, kRstd, dq, dk, dv, db, dg, dA, dBias);
    }
    if ASCEND_IS_AIV {
        KdaBwdFusedAivKernel kernel;
        RunSide(kernel, tilingData.seqLen, tilingData.chunkNum, tilingData.headNum,
                scaleBits, lowerBoundBits, tilingData.useBetaSigmoid, tilingData.useL2Norm, aqk, vNew, dO, h, qg, kg, gk, q, k, v, akk,
                rawG, beta, aLog, dtBias, qRstd, kRstd, dq, dk, dv, db, dg, dA, dBias);
    }
#else
    (void)tilingData;
#endif
}

#undef KDA_BWD_FUSED_COMPILE
