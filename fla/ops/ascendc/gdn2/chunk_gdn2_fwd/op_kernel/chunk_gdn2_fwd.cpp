/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#include "kernel_operator.h"
#include "chunk_gdn2_fwd_tiling_key.h"
#include "chunk_gdn2_fwd_struct.h"
#include "chunk_gdn2_fwd_backend.h"
#include "chunk_gdn2_fwd_generic.h"
#include "../../chunk_gdn2_fwd_prepare/op_kernel/standalone/chunk_gdn2_fwd_prepare_kernel.h"

template <uint32_t NORM_MODE, uint32_t GATE_MODE, bool USE_EXP2, bool FP16>
__global__ __aicore__ void chunk_gdn2_fwd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b_gate, GM_ADDR w_gate,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR initial_state,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR attn_out, GM_ADDR final_state,
    GM_ADDR v_new, GM_ADDR h, GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Gdn2Forward::ChunkGdn2FwdTilingData);
    GET_TILING_DATA_WITH_STRUCT(Gdn2Forward::ChunkGdn2FwdTilingData,
                                tilingData, tiling);

    if constexpr (GATE_MODE == 3) {
        using DataT = std::conditional_t<NORM_MODE == 1, float,
            std::conditional_t<FP16, half, bfloat16_t>>;
        auto userWorkspace = AscendC::GetUserWorkspace(workspace);
        if (userWorkspace != nullptr) {
            Gdn2Forward::GenericArgs args{q, k, v, g, b_gate, w_gate, a_log, dt_bias,
                cu_seqlens, chunk_indices, initial_state,
                {gk, aqk, akk, w, u, qg, kg, qg_scaled, q_hat, k_hat, q_rstd, k_rstd,
                 attn_out, final_state, v_new, h}, userWorkspace};
            Gdn2Forward::GenericForward<DataT> op;
            op.Run(args, tilingData);
        }
    } else {
        Gdn2Prepare::PrepareKernelArgs args{};
        args.q = q;
        args.k = k;
        args.v = v;
        args.rawGate = g;
        args.bGate = b_gate;
        args.wGate = w_gate;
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
        args.tiling.headDim = tilingData.headDim;
        args.tiling.totalChunks = static_cast<uint32_t>(tilingData.totalChunks);
        args.tiling.usedCoreNum = static_cast<uint32_t>(tilingData.usedCoreNum);
        args.tiling.headsPerPartition =
            static_cast<uint32_t>(tilingData.headsPerPartition);
        args.tiling.stopStage = 7;
        args.tiling.epsilon = tilingData.epsilon;
        args.tiling.lowerBound = tilingData.lowerBound;
        args.tiling.scale = tilingData.scale;
        args.tiling.isVarLen = tilingData.isVarLen;
        args.tiling.inputSequenceMajor = tilingData.inputSequenceMajor;
        args.tiling.hasDtBias = tilingData.hasDtBias;
        args.tiling.forwardOnly = (tilingData.outputMask & 1U) != 0;

        using Policy = Gdn2Prepare::PrepareCompilePolicy<
            static_cast<Gdn2Prepare::QkNormMode>(NORM_MODE),
            Gdn2Prepare::BetaMode::Raw,
            static_cast<Gdn2Prepare::GateMode>(GATE_MODE), USE_EXP2,
            GATE_MODE == 2, Gdn2Prepare::OutputMode::Save, FP16>;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        // Bit 3 belongs only to the mixed descriptor. This path has two
        // physical GM banks per workgroup, but retains one UB set per lane.
        Gdn2Prepare::RunPrepare<float, float, Policy>(args, (tilingData.outputMask & 8U) != 0);
#else
        Gdn2Prepare::RunPrepare<float, float, Policy>(args);
#endif
        AscendC::SyncAll<false>();
        if (tilingData.stopStage == 9) return;
        const auto *raw = reinterpret_cast<__gm__ const Gdn2Forward::ChunkGdn2FwdTilingData *>(tiling);
        Gdn2Forward::RunBackend<USE_EXP2>(args, raw->coreTaskBounds, initial_state,
            cu_seqlens, chunk_indices, attn_out, final_state, v_new, h, tilingData);
    }
}
