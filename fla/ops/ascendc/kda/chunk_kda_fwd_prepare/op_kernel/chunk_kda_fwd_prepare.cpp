/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
#include "chunk_kda_fwd_prepare_runtime_key.h"
#include "arch22/chunk_kda_fwd_prepare_vector.h"
#include "arch22/chunk_kda_fwd_prepare_cube.h"
#else
#include "chunk_kda_fwd_prepare_tiling_key.h"
#include "chunk_kda_fwd_prepare_kernel.h"
#endif

namespace KdaPrepare {
template <typename TilingT>
__aicore__ inline bool UnpackPrepareArgs(
    PrepareKernelArgs &args,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff, GM_ADDR workspace,
    const TilingT &tilingData)
{
    args.q = q; args.k = k; args.v = v; args.rawGate = g; args.beta = beta;
    args.aLog = a_log; args.dtBias = dt_bias; args.cuSeqlens = cu_seqlens;
    args.chunkIndices = chunk_indices; args.gk = gk; args.aqk = aqk; args.akk = akk;
    args.w = w; args.u = u; args.qg = qg; args.kg = kg; args.qgScaled = qg_scaled;
    args.qHat = q_hat; args.kHat = k_hat; args.qRstd = q_rstd; args.kRstd = k_rstd;
    args.betaEff = beta_eff;
    args.workspace = AscendC::GetUserWorkspace(workspace);
    if (args.workspace == nullptr) {
        return false;
    }
    args.tiling.batch = static_cast<uint32_t>(tilingData.batch);
    args.tiling.seqNum = static_cast<uint32_t>(tilingData.seqNum);
    args.tiling.seqLen = static_cast<uint32_t>(tilingData.seqLen);
    args.tiling.qkHeadNum = static_cast<uint32_t>(tilingData.qkHeadNum);
    args.tiling.valueHeadNum = static_cast<uint32_t>(tilingData.valueHeadNum);
    args.tiling.totalChunks = static_cast<uint32_t>(tilingData.totalChunks);
    args.tiling.usedCoreNum = static_cast<uint32_t>(tilingData.usedCoreNum);
    args.tiling.headsPerPartition = static_cast<uint32_t>(tilingData.headsPerPartition);
    args.tiling.epsilon = tilingData.epsilon;
    args.tiling.lowerBound = tilingData.lowerBound;
    args.tiling.scale = tilingData.scale;
    args.tiling.isVarLen = tilingData.isVarLen;
    args.tiling.inputSequenceMajor = tilingData.inputSequenceMajor;
    args.tiling.hasDtBias = tilingData.hasDtBias;
    args.tiling.normMode = tilingData.normMode;
    args.tiling.betaMode = tilingData.betaMode;
    args.tiling.gateMode = tilingData.gateMode;
    args.tiling.outputMode = tilingData.outputMode;
    args.tiling.pipelineVariant = tilingData.pipelineVariant;
    args.tiling.useExp2 = tilingData.useExp2;
    return true;
}

__aicore__ inline void LoadPrepareWireFromGm(GM_ADDR tiling, PrepareTilingWire &out)
{
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&out);
    constexpr uint32_t words = sizeof(PrepareTilingWire) / 4;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4, &w, 4);
    }
}
} // namespace KdaPrepare

#ifndef FLA_DIRECT_LAUNCH
#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
template <uint32_t NORM_MODE, uint32_t GATE_MODE>
#else
template <int D_T_GATE, int D_T_BETA, uint32_t NORM_MODE,
          uint32_t BETA_MODE, uint32_t GATE_MODE,
          bool USE_EXP2, bool SAFE_GATE, uint32_t OUTPUT_MODE>
#endif
__global__ __aicore__ void chunk_kda_fwd_prepare(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff, GM_ADDR workspace,
    GM_ADDR tiling)
{
    #if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    REGISTER_TILING_DEFAULT(KdaPrepare::ChunkKdaFwdPrepareTilingData);
    GET_TILING_DATA_WITH_STRUCT(KdaPrepare::ChunkKdaFwdPrepareTilingData,
                                tilingData, tiling);

    KdaPrepare::PrepareKernelArgs args{};
    args.q = q;
    args.k = k;
    args.v = v;
    args.rawGate = g;
    args.beta = beta;
    args.aLog = a_log;
    args.dtBias = dt_bias;
    args.cuSeqlens = cu_seqlens;
    args.chunkIndices = chunk_indices;
    args.gk = gk;
    args.aqk = aqk;
    args.akk = akk;
    args.w = w;
    args.u = u;
    args.qg = qg;
    args.kg = kg;
    args.qgScaled = qg_scaled;
    args.qHat = q_hat;
    args.kHat = k_hat;
    args.qRstd = q_rstd;
    args.kRstd = k_rstd;
    args.betaEff = beta_eff;
    args.workspace = AscendC::GetUserWorkspace(workspace);
    if (args.workspace == nullptr) {
        return;
    }
    args.tiling.batch = static_cast<uint32_t>(tilingData.batch);
    args.tiling.seqNum = static_cast<uint32_t>(tilingData.seqNum);
    args.tiling.seqLen = static_cast<uint32_t>(tilingData.seqLen);
    args.tiling.qkHeadNum = static_cast<uint32_t>(tilingData.qkHeadNum);
    args.tiling.valueHeadNum =
        static_cast<uint32_t>(tilingData.valueHeadNum);
    args.tiling.totalChunks = static_cast<uint32_t>(tilingData.totalChunks);
    args.tiling.usedCoreNum = static_cast<uint32_t>(tilingData.usedCoreNum);
    args.tiling.headsPerPartition =
        static_cast<uint32_t>(tilingData.headsPerPartition);
    args.tiling.epsilon = tilingData.epsilon;
    args.tiling.lowerBound = tilingData.lowerBound;
    args.tiling.scale = tilingData.scale;
    args.tiling.isVarLen = tilingData.isVarLen;
    args.tiling.inputSequenceMajor = tilingData.inputSequenceMajor;
    args.tiling.hasDtBias = tilingData.hasDtBias;
    args.tiling.normMode = tilingData.normMode;
    args.tiling.betaMode = tilingData.betaMode;
    args.tiling.gateMode = tilingData.gateMode;
    args.tiling.outputMode = tilingData.outputMode;
    args.tiling.pipelineVariant = tilingData.pipelineVariant;
    args.tiling.useExp2 = tilingData.useExp2;

#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
    static_assert(NORM_MODE<=1 && GATE_MODE<=2);
    KdaPrepare::Arch22::Run<NORM_MODE,GATE_MODE,DTYPE_G,DTYPE_BETA>(args);
#else
    using Policy = KdaPrepare::PrepareCompilePolicy<
        static_cast<KdaPrepare::QkNormMode>(NORM_MODE),
        static_cast<KdaPrepare::BetaMode>(BETA_MODE),
        static_cast<KdaPrepare::GateMode>(GATE_MODE), USE_EXP2, SAFE_GATE,
        static_cast<KdaPrepare::OutputMode>(OUTPUT_MODE)>;
    using GateT = typename KdaPrepare::PrepareStorageType<D_T_GATE>::type;
    using BetaT = typename KdaPrepare::PrepareStorageType<D_T_BETA>::type;
    KdaPrepare::RunPrepare<GateT, BetaT, Policy>(args);
#endif
}

#endif // FLA_DIRECT_LAUNCH
