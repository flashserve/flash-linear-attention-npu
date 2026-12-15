/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#include "chunk_kda_fwd_fused.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/arch35/chunk_kda_fwd_tiling_impl.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_common.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_impl.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#endif

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

struct FusedArgs {
    using Address = GM_ADDR;
    Address q, k, v, g, beta, aLog, dtBias, initial, cu, indices;
    Address out, final, gk, aqk, akk, w, u, qg, kg, vNew, h, workspace;
};

template <bool Safe, typename BetaT>
__global__ __aicore__ __schedmode__(1) void KdaFusedKernel(FusedArgs a, FusedTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(a.workspace);
    GM_ADDR workspace = AscendC::GetUserWorkspace(a.workspace);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (t.stage != FusedTiling::Stage::Full) {
        auto addr = KdaForward::ResolveAddresses(
            a.final, a.gk, a.w, a.u, a.qg, a.kg, a.vNew, a.h, workspace, t);
        if (t.stage == FusedTiling::Stage::Prepare) {
            AscendC::TPipe pipe;
            KdaForward::RunFrontEnd<Safe, bfloat16_t, float, BetaT, FusedTiling, 64, 128, 128>(
                a.q, a.k, a.v, a.g, a.beta, a.aLog, a.dtBias, a.initial, a.cu, a.indices,
                a.aqk, a.akk, addr, workspace, t, pipe);
        } else if (t.stage == FusedTiling::Stage::Recurrent) {
            KdaForward::RunFwdH<bfloat16_t, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(
                a.initial, a.cu, a.indices, addr, workspace, t);
        } else {
            KdaFinalize::FinalizeArgs args{};
            args.qgScaled = addr.qgScaled;
            args.aqk = a.aqk;
            args.vNew = a.vNew;
            args.h = a.h;
            args.cuSeqlens = a.cu;
            args.chunkIndices = a.indices;
            args.attnOut = a.out;
            args.tiling.batch = t.batch;
            args.tiling.seqNum = t.seqNum;
            args.tiling.seqLen = t.seqlen;
            args.tiling.valueHeadNum = t.vHeadNum;
            args.tiling.totalChunks = t.totalChunks;
            args.tiling.usedCoreNum = t.outputUsedCoreNum;
            args.tiling.headsPerPartition = t.vHeadNum;
            args.tiling.isVarLen = t.isVarLen;
            args.tiling.outputSequenceMajor = true;
            KdaFinalize::RunFinalize<false, false, true>(args);
        }
        return;
    }
    AscendC::TPipe pipe;
    KdaForward::arch35::Run<Safe, bfloat16_t, BetaT, FusedTiling, 64, 128, 128>(
        a.q, a.k, a.v, a.g, a.beta, a.aLog, a.dtBias, a.initial, a.cu, a.indices,
        a.out, a.final, a.gk, a.aqk, a.akk, a.w, a.u, a.qg, a.kg, a.vNew, a.h, workspace, t, pipe);
#else
    KdaForward::RunGeneric<Safe, bfloat16_t, BetaT, FusedTiling, 64, 128, 128>(
        a.q, a.k, a.v, a.g, a.beta, a.aLog, a.dtBias, a.initial, a.cu, a.indices,
        a.out, a.final, a.gk, a.aqk, a.akk, a.w, a.u, a.qg, a.kg, a.vNew, a.h, workspace, t);
#endif
}

template <typename BetaT>
void LaunchTypedFused(const FusedArgs &args, FusedTiling t, aclrtStream stream)
{
    auto launch = [&](FusedTiling::Stage stage) {
        t.stage = stage;
        if (t.safeGate) {
            KdaFusedKernel<true, BetaT><<<t.prepareUsedCoreNum, nullptr, stream>>>(args, t);
        } else {
            KdaFusedKernel<false, BetaT><<<t.prepareUsedCoreNum, nullptr, stream>>>(args, t);
        }
    };
    if (t.stage == FusedTiling::Stage::Full) {
        return launch(t.stage);
    }
    launch(FusedTiling::Stage::Prepare);
    launch(FusedTiling::Stage::Recurrent);
    launch(FusedTiling::Stage::Finalize);
}

} // namespace

void LaunchFused(const LaunchPlan &plan, const FusedTiling &tiling, aclrtStream stream)
{
    const auto &p = plan.prepare;
    const auto &r = plan.recurrent;
    FusedArgs args{p.q, p.k, p.v, p.rawGate, p.beta, p.aLog, p.dtBias, r.initialState, p.cuSeqlens,
                   p.chunkIndices, plan.finalize.attnOut, r.finalState, p.gk, p.aqk, p.akk, p.w, p.u,
                   p.qg, p.kg, r.vNew, r.h, p.workspace};
    if (plan.betaFp32) {
        return LaunchTypedFused<float>(args, tiling, stream);
    }
    LaunchTypedFused<bfloat16_t>(args, tiling, stream);
}

size_t BuildFusedTiling(const LaunchPlan &plan, FusedTiling &t, uint32_t cores, size_t sys, bool arch35)
{
    const auto &p = plan.prepare.tiling;
    t.batch = p.batch;
    t.seqNum = p.seqNum;
    t.qHeadNum = p.qkHeadNum;
    t.vHeadNum = p.valueHeadNum;
    t.seqlen = p.seqLen;
    t.totalChunks = p.totalChunks;
    t.scale = p.scale;
    t.lowerBound = p.lowerBound;
    t.hasInitialState = plan.recurrent.tiling.useInitialState;
    t.isVarLen = p.isVarLen;
    t.inputSequenceMajor = p.inputSequenceMajor;
    t.hasALog = t.useGateInKernel = p.gateMode != CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP;
    t.hasDtBias = p.hasDtBias;
    t.storeQG = p.outputMode == CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE;
    t.storeFinalState = plan.recurrent.tiling.storeFinalState;
    const auto options = optiling::arch35::ConfigureChunkKdaFwdArch35(
        arch35, true, plan.gateFp32, t.hasALog, t.useGateInKernel, t.safeGate, t.isVarLen, t.seqlen, t.vHeadNum,
        t.chunkSize, t.kHeadDim, t.vHeadDim, t.storeQG, t.storeVNew, t.storeH);
    t.computeGateInPrepare = options.computeGateInPrepare;
    t.fusePostWu = options.fusePostWu;
    t.fusePostWuIntoFwdH = options.fusePostWuIntoFwdH;
    t.useDenseFwdH = options.useDenseFwdH;
    // Use separate launches for variable tails and when the dense A5 path
    // would reuse the same core for multiple heads.
    if (arch35 && ((!t.useDenseFwdH && t.totalChunks > 1) ||
                   (t.useDenseFwdH && t.batch * t.vHeadNum > cores))) {
        t.stage = FusedTiling::Stage::Prepare;
    }
    t.gateDataType = plan.gateFp32 ? 2 : 1;
    t.gateUsedCoreNum = 2 * cores;
    t.prepareUsedCoreNum = t.postWuUsedCoreNum = t.outputUsedCoreNum = cores;

    // Match the workspace layout in chunk_kda_fwd_tiling.cpp. FwdH offsets
    // are relative to its own base, while the front end uses absolute offsets.
    size_t cursor = 0;
    const auto reserve = [&cursor](size_t bytes) {
        constexpr size_t alignment = 512;
        const auto offset = cursor;
        cursor += (bytes + alignment - 1) / alignment * alignment;
        return offset;
    };
    const size_t tokenHeads = t.batch * t.vHeadNum * t.seqlen;
    const size_t vectorBytes = tokenHeads * t.kHeadDim * sizeof(uint16_t);
    const size_t matrixBytes = tokenHeads * t.chunkSize * sizeof(float);
    const size_t tileBytes = t.chunkSize * t.kHeadDim * sizeof(float);
    const size_t stateBytes = t.kHeadDim * t.vHeadDim * sizeof(float);
    t.finalStateStorageOffset = t.storeFinalState ? 0 : reserve(t.seqNum * t.vHeadNum * stateBytes);
    t.qgStorageOffset = t.storeQG ? 0 : reserve(vectorBytes);
    t.qgScaledOffset = reserve(vectorBytes);
    t.prepareAqkFp32Offset = reserve(matrixBytes);
    t.prepareAkkFp32Offset = reserve(matrixBytes);
    const size_t solve = (t.safeGate ? 4 : 1) * 5 * t.chunkSize * t.chunkSize * sizeof(float);
    const size_t scores = 4 * 3 * t.chunkSize * t.kHeadDim * sizeof(uint16_t);
    t.prepareScratchOffset = reserve(cores * (solve + scores));
    // PostWu writes whole chunks even when individual sequences end in a partial chunk.
    t.postWuScratchOffset = reserve(t.fusePostWu ? 0 : t.batch * t.totalChunks * t.vHeadNum * tileBytes);
    t.fwdHWorkspaceBaseOffset = cursor;
    t.vWorkspaceOffset = reserve(2 * cores * tileBytes) - t.fwdHWorkspaceBaseOffset;
    t.vUpdateWorkspaceOffset = reserve(2 * cores * tileBytes) - t.fwdHWorkspaceBaseOffset;
    t.kDecayWorkspaceOffset = reserve(2 * cores * tileBytes) - t.fwdHWorkspaceBaseOffset;
    t.hWorkspaceOffset = reserve(2 * cores * stateBytes) - t.fwdHWorkspaceBaseOffset;
    const size_t seqBytes = ((t.isVarLen ? t.seqNum : 1) + 1) * sizeof(int64_t);
    t.numSeqWorkspaceOffset = reserve(seqBytes) - t.fwdHWorkspaceBaseOffset;
    t.numChunksWorkspaceOffset = reserve(seqBytes) - t.fwdHWorkspaceBaseOffset;
    t.outputScratchOffset = reserve(2 * tokenHeads * t.vHeadDim * sizeof(float));
    return sys + cursor;
}

} // namespace ascend_ops::ChunkKdaFwdDirect
