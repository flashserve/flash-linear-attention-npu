/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <tuple>
#include <type_traits>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_host/chunk_gated_delta_rule_fwd_h_tiling_processor.h"

#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_common.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/arch35/chunk_kda_fwd_tiling_impl.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_struct.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_cube.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_vec.h"
#else
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp"
#endif
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling_processor.h"

namespace ascend_ops::ChunkKdaFwdDirect {
#ifndef KDA_DIRECT_ARCH22
template <uint32_t Norm, uint32_t Beta, bool Exp2>
void LaunchPrepareVariant(const KdaPrepare::PrepareKernelArgs &, bool, bool, aclrtStream);
#endif

namespace {

constexpr uint64_t WORKSPACE_ALIGN = 512;
constexpr uint64_t SOLVE_SCRATCH_SLOTS = 5;
constexpr uint64_t SOLVE_PIPELINE_DEPTH = 4;
constexpr uint64_t SCORE_QUEUE_SLOTS = 4;
constexpr uint64_t SCORE_SCRATCH_PLANES = 3;

constexpr int64_t DIM = 128;
constexpr int64_t CHUNK = 64;
constexpr int64_t MAX_GROUP = 16;
// Keep in sync with kChunkKdaFwdV2MinWorkItems in stable_chunk_kda_fwd.cpp.
constexpr int64_t THREE_STAGE_MIN_WORK = 4096;
constexpr double DEFAULT_EPSILON = 1.0e-6;
using OptionalTensor = c10::optional<at::Tensor>;
using Result = std::tuple<at::Tensor, OptionalTensor, OptionalTensor, at::Tensor, at::Tensor,
                          OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
                          OptionalTensor, OptionalTensor, OptionalTensor>;

struct Shape {
    int64_t batch;
    int64_t tokens;
    int64_t hk;
    int64_t hv;
    int64_t sequences;
    int64_t chunks;
    bool packed;
    bool sequenceMajor;
    std::vector<int64_t> counts;
    std::vector<int64_t> metadata;
};

struct DirectKdaTilingData {
    int64_t batch;
    int64_t seqNum;
    int64_t qHeadNum;
    int64_t vHeadNum;
    int64_t seqlen;
    int64_t kHeadDim;
    int64_t vHeadDim;
    int64_t chunkSize;
    int64_t totalChunks;
    float scale;
    bool hasInitialState;
    bool outputFinalState;
    bool isVarLen;
    bool safeGate;
    bool inputSequenceMajor;
    bool computeGateInPrepare;
    bool hasALog;
    bool hasDtBias;
    float lowerBound;
    bool fusePostWu;
    bool useGateInKernel;
    bool storeQG;
    int64_t inputRank;
    int64_t gateDataType;
    int64_t gateUsedCoreNum;
    int64_t prepareUsedCoreNum;
    int64_t postWuUsedCoreNum;
    int64_t outputUsedCoreNum;
    int64_t qgScaledOffset;
    int64_t wSeedOffset;
    int64_t uSeedOffset;
    int64_t prepareAqkFp32Offset;
    int64_t prepareAkkFp32Offset;
    int64_t prepareScratchOffset;
    int64_t postWuScratchOffset;
    int64_t fwdHWorkspaceBaseOffset;
    int64_t outputScratchOffset;
    ChunkGatedDeltaRuleFwdHTilingData state;
};

struct DirectOutputs {
    at::Tensor attnOut;
    at::Tensor finalState;
    at::Tensor aqk;
    at::Tensor akk;
    at::Tensor w;
    at::Tensor u;
    at::Tensor qg;
    at::Tensor kg;
    at::Tensor vNew;
    at::Tensor h;
};

struct LaunchPlan {
    KdaPrepare::PrepareKernelArgs prepare{};
    GDN::FwdHKernelArgs recurrent{};
    KdaFinalize::FinalizeArgs finalize{};
    uint32_t recurrentBlocks = 0;
    bool half = false;
    bool gateFp32 = false;
    bool betaFp32 = false;
    bool arch22 = false;
    bool denseT16 = false;
    bool useInputMover = false;
};

uint64_t AlignUp(uint64_t value)
{
    return (value + WORKSPACE_ALIGN - 1) / WORKSPACE_ALIGN * WORKSPACE_ALIGN;
}

uint8_t *Ptr(const at::Tensor &t)
{
    return t.defined() ? static_cast<uint8_t *>(t.data_ptr()) : nullptr;
}

// Both interfaces use the original direct stages. Only the raw-g interface
// computes the prefix sum before Prepare. The legacy input is already gk.
template <bool SAFE_GATE, typename T, typename BetaT>
__global__ __aicore__ void ChunkKdaPrepareDirectKernel(
    KdaPrepare::PrepareKernelArgs p, GM_ADDR initialState, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(p.workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(p.workspace);
    if (p.rawGate != nullptr && !tiling.computeGateInPrepare) {
        KdaForward::RunGateCumsum(p.rawGate, p.aLog, p.dtBias, p.cuSeqlens, p.gk, tiling);
        AscendC::SyncAll<false>();
    }
    AscendC::TPipe pipe;
    GM_ADDR wSeed = tiling.fusePostWu ? p.w : userWorkspace + tiling.wSeedOffset;
    GM_ADDR uSeed = tiling.fusePostWu ? p.u : userWorkspace + tiling.uSeedOffset;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if (tiling.chunkSize == 64 && tiling.kHeadDim == 128 && tiling.vHeadDim == 128 &&
        (p.rawGate != nullptr || SAFE_GATE)) {
        KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, float, BetaT, DirectKdaTilingData, 64, 128, 128>(
            p.q, p.k, p.v, p.gk, p.rawGate, p.aLog, p.dtBias, p.beta, initialState,
            p.cuSeqlens, p.chunkIndices, p.aqk, p.akk, p.qg, userWorkspace + tiling.qgScaledOffset,
            wSeed, uSeed, p.kg, userWorkspace, tiling, pipe, tiling.storeQG);
        return;
    }
#endif
    KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, float, BetaT, DirectKdaTilingData, 0, 0, 0>(
        p.q, p.k, p.v, p.gk, p.rawGate, p.aLog, p.dtBias, p.beta, initialState,
        p.cuSeqlens, p.chunkIndices, p.aqk, p.akk, p.qg, userWorkspace + tiling.qgScaledOffset,
        wSeed, uSeed, p.kg, userWorkspace, tiling, pipe, tiling.storeQG);
}

template <typename T, typename BetaT>
__global__ __aicore__ void ChunkKdaPostWuDirectKernel(
    KdaPrepare::PrepareKernelArgs p, GM_ADDR initialState, GM_ADDR vNew, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(p.workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(p.workspace);
    AscendC::TPipe pipe;
    KdaPostWu::RunChunkKdaPostWu<T, float, BetaT>(
        p.q, p.k, p.v, p.gk, p.beta, initialState, p.cuSeqlens, p.chunkIndices,
        userWorkspace + tiling.wSeedOffset, p.akk, userWorkspace + tiling.uSeedOffset,
        p.w, p.u, p.kg, vNew, userWorkspace, tiling, pipe);
}

template <typename T, typename TileShapes>
__aicore__ inline void RunChunkKdaFwdHDirect(
    const GDN::FwdHKernelArgs &r, GM_ADDR userWorkspace, const DirectKdaTilingData &tiling)
{
    using FwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernel<
        T, float, float, float, TileShapes, true, false, true>;
    FwdHKernel stateOp;
    stateOp.InitFromData(r.k, r.w, r.u, r.gk, r.gk, r.initialState, r.cuSeqlens, r.chunkIndices,
                         r.h, r.vNew, r.finalState, tiling.state, userWorkspace + tiling.fwdHWorkspaceBaseOffset);
    stateOp.Process();
}

template <typename T>
__global__ __aicore__ void ChunkKdaFwdHDirectKernel(GDN::FwdHKernelArgs r, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(r.workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(r.workspace);
    if (tiling.vHeadDim > 128) {
        RunChunkKdaFwdHDirect<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes256>(r, userWorkspace, tiling);
    } else {
        RunChunkKdaFwdHDirect<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(r, userWorkspace, tiling);
    }
}

template <typename T, typename BetaT>
__global__ __aicore__ void ChunkKdaOutputDirectKernel(
    KdaPrepare::PrepareKernelArgs p, GM_ADDR initialState, KdaFinalize::FinalizeArgs f, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(p.workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(p.workspace);
    f.qgScaled = userWorkspace + tiling.qgScaledOffset;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // The standalone A5 output stage runs after FwdH on the same stream.
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        if (tiling.chunkSize == 64 && tiling.vHeadDim == 128 &&
            (p.rawGate != nullptr || tiling.seqlen % tiling.chunkSize == 0)) {
            KdaFinalize::RunFinalize<false, false, true>(f);
            return;
        }
    }
#endif
    AscendC::TPipe pipe;
    KdaFinalize::RunChunkKdaOutput<T, float, BetaT>(
        p.q, p.k, p.v, p.gk, p.beta, initialState, p.cuSeqlens, p.chunkIndices, f.qgScaled,
        f.aqk, f.vNew, f.h, f.attnOut, userWorkspace, tiling, pipe);
}

template <typename T, typename BetaT>
void LaunchStages(const LaunchPlan &plan, const DirectKdaTilingData &tiling, aclrtStream stream)
{
    const auto blocks = tiling.prepareUsedCoreNum;
    const auto &p = plan.prepare;
    const auto &r = plan.recurrent;
    auto initial = p.rawGate == nullptr ? nullptr : r.initialState;
    if (tiling.safeGate) {
        ChunkKdaPrepareDirectKernel<true, T, BetaT><<<blocks, nullptr, stream>>>(p, initial, tiling);
    } else {
        ChunkKdaPrepareDirectKernel<false, T, BetaT><<<blocks, nullptr, stream>>>(p, initial, tiling);
    }
    if (!tiling.fusePostWu) {
        ChunkKdaPostWuDirectKernel<T, BetaT><<<blocks, nullptr, stream>>>(p, r.initialState, r.vNew, tiling);
    }
    ChunkKdaFwdHDirectKernel<T><<<blocks, nullptr, stream>>>(r, tiling);
    ChunkKdaOutputDirectKernel<T, BetaT><<<blocks, nullptr, stream>>>(p, r.initialState, plan.finalize, tiling);
}

template <bool StoreFinal, bool DenseT16, bool StateVFirst, bool Exp2>
__global__ __aicore__ void KdaRecurrentKernel(GDN::FwdHKernelArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(args.workspace);
    args.workspace = AscendC::GetUserWorkspace(args.workspace);
    using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::KEY_GK, Exp2, true, StoreFinal, DenseT16>;
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
    // KDA uses only the key-wise gate. The scalar-gate dispatch also defines
    // the legacy GDN types already used by ChunkKdaFwdHDirectKernel.
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        if (args.tiling.useInitialState || StoreFinal || args.tiling.seqlen > GDN::FWD_H_CHUNK) {
            GDN::ChunkFwdHCubeArch22<Policy, StateVFirst> cube;
            cube.Init(args);
            cube.Process();
        }
    }
    if ASCEND_IS_AIV {
        GDN::ChunkFwdHVecArch22<float, Policy, StateVFirst> vec;
        vec.Init(args);
        vec.Process();
    }
#else
    GDN::RunFwdHTyped<float, Policy, StateVFirst>(args);
#endif
}

template <bool StoreFinal, bool DenseT16, bool Exp2>
void LaunchStateLayout(const LaunchPlan &plan, aclrtStream stream)
{
    if (plan.finalize.tiling.stateVFirst) {
        KdaRecurrentKernel<StoreFinal, DenseT16, true, Exp2><<<plan.recurrentBlocks, nullptr, stream>>>(plan.recurrent);
    } else {
        KdaRecurrentKernel<StoreFinal, DenseT16, false, Exp2><<<plan.recurrentBlocks, nullptr, stream>>>(plan.recurrent);
    }
}

template <bool StoreFinal, bool Exp2>
void LaunchState(const LaunchPlan &plan, aclrtStream stream)
{
#ifdef KDA_DIRECT_ARCH22
    if (plan.denseT16) {
        return LaunchStateLayout<StoreFinal, true, Exp2>(plan, stream);
    }
#endif
    LaunchStateLayout<StoreFinal, false, Exp2>(plan, stream);
}

__global__ __aicore__ void KdaFinalizeKernel(KdaFinalize::FinalizeArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    KdaFinalize::DispatchFinalize<false>(args);
}

#ifndef KDA_DIRECT_ARCH22
__global__ __aicore__ void KdaFinalizeMoverKernel(KdaFinalize::FinalizeArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KdaFinalize::DispatchFinalize<true>(args);
}
#endif

void LaunchRecurrent(const LaunchPlan &plan, aclrtStream stream)
{
    const bool storeFinal = plan.recurrent.tiling.storeFinalState;
    if (plan.prepare.tiling.useExp2) {
        return storeFinal ? LaunchState<true, true>(plan, stream) : LaunchState<false, true>(plan, stream);
    }
    return storeFinal ? LaunchState<true, false>(plan, stream) : LaunchState<false, false>(plan, stream);
}

void LaunchFinalize(const LaunchPlan &plan, aclrtStream stream)
{
    const auto blocks = plan.finalize.tiling.usedCoreNum;
#ifndef KDA_DIRECT_ARCH22
    if (plan.useInputMover) {
        KdaFinalizeMoverKernel<<<blocks, nullptr, stream>>>(plan.finalize);
        return;
    }
#endif
    KdaFinalizeKernel<<<blocks, nullptr, stream>>>(plan.finalize);
}

void LaunchThreeStages(const LaunchPlan &plan, aclrtStream stream)
{
    const auto &p = plan.prepare;
#ifdef KDA_DIRECT_ARCH22
    if (plan.gateFp32) {
        plan.betaFp32 ? LaunchTypedPrepare<float, float>(p, stream)
                      : LaunchTypedPrepare<float, bfloat16_t>(p, stream);
    } else {
        plan.betaFp32 ? LaunchTypedPrepare<bfloat16_t, float>(p, stream)
                      : LaunchTypedPrepare<bfloat16_t, bfloat16_t>(p, stream);
    }
#else
    using Launcher = void (*)(const KdaPrepare::PrepareKernelArgs &, bool, bool, aclrtStream);
    static constexpr Launcher variants[2][3][2] = {
        {{LaunchPrepareVariant<0, 0, false>, LaunchPrepareVariant<0, 0, true>},
         {LaunchPrepareVariant<0, 1, false>, LaunchPrepareVariant<0, 1, true>},
         {LaunchPrepareVariant<0, 2, false>, LaunchPrepareVariant<0, 2, true>}},
        {{LaunchPrepareVariant<1, 0, false>, LaunchPrepareVariant<1, 0, true>},
         {LaunchPrepareVariant<1, 1, false>, LaunchPrepareVariant<1, 1, true>},
         {LaunchPrepareVariant<1, 2, false>, LaunchPrepareVariant<1, 2, true>}},
    };
    const auto &t = p.tiling;
    variants[t.normMode][t.betaMode][t.useExp2](p, plan.gateFp32, plan.betaFp32, stream);
#endif
    LaunchRecurrent(plan, stream);
    LaunchFinalize(plan, stream);
}

size_t BuildDirectTiling(const Shape &shape, LaunchPlan &plan, DirectKdaTilingData &t,
                         uint32_t blockDim, size_t sysWorkspace)
{
    const auto &p = plan.prepare.tiling;
    t.batch = shape.batch;
    t.seqNum = shape.sequences;
    t.qHeadNum = shape.hk;
    t.vHeadNum = shape.hv;
    t.seqlen = shape.tokens;
    t.totalChunks = shape.chunks;
    t.inputRank = 4;
    t.scale = p.scale;
    t.lowerBound = p.lowerBound;
    t.isVarLen = p.isVarLen;
    t.inputSequenceMajor = p.inputSequenceMajor;
    t.useGateInKernel = t.hasALog = p.gateMode != CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP;
    t.hasDtBias = p.hasDtBias;
    t.storeQG = p.outputMode == CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE;
    t.gateDataType = plan.gateFp32 ? 2 : 1;
    t.gateUsedCoreNum = 2 * blockDim;
    t.outputFinalState = plan.recurrent.tiling.storeFinalState;
    t.prepareUsedCoreNum = t.postWuUsedCoreNum = t.outputUsedCoreNum = blockDim;

    // Reuse storage between phases. The scaled queries live until the output stage.
    const uint64_t tokenHeads = t.batch * t.vHeadNum * t.seqlen;
    const uint64_t phaseBase = AlignUp(tokenHeads * t.kHeadDim * sizeof(uint16_t));
    t.qgScaledOffset = 0;
    t.wSeedOffset = phaseBase;
    t.uSeedOffset = t.wSeedOffset + phaseBase;
    t.prepareAqkFp32Offset = t.uSeedOffset + AlignUp(tokenHeads * t.vHeadDim * sizeof(uint16_t));
    const uint64_t matrixBytes = AlignUp(tokenHeads * t.chunkSize * sizeof(float));
    t.prepareAkkFp32Offset = t.prepareAqkFp32Offset + matrixBytes;
    t.prepareScratchOffset = t.prepareAkkFp32Offset + matrixBytes;
    const uint64_t solve = (t.safeGate ? SOLVE_PIPELINE_DEPTH : 1) * SOLVE_SCRATCH_SLOTS *
                           t.chunkSize * t.chunkSize * sizeof(float);
    const uint64_t scores = SCORE_QUEUE_SLOTS * SCORE_SCRATCH_PLANES * t.chunkSize * t.kHeadDim * sizeof(uint16_t);
    const uint64_t prepareEnd = t.prepareScratchOffset + blockDim * (solve + scores);
    t.postWuScratchOffset = t.prepareAqkFp32Offset;
    const uint64_t postEnd = t.postWuScratchOffset +
        t.batch * t.vHeadNum * t.totalChunks * t.chunkSize * t.kHeadDim * sizeof(float);
    t.fwdHWorkspaceBaseOffset = t.outputScratchOffset = phaseBase;
    const uint64_t outputEnd = phaseBase + 2 * tokenHeads * t.vHeadDim * sizeof(float);

    optiling::ChunkGatedDeltaRuleFwdHTilingContext stateContext{};
    stateContext.seqlen = t.seqlen;
    stateContext.kNumHead = stateContext.vNumHead = t.vHeadNum;
    stateContext.kHeadDim = t.kHeadDim;
    stateContext.vHeadDim = t.vHeadDim;
    stateContext.shapeBatchDim = t.batch;
    stateContext.hasCuSeqlens = t.isVarLen;
    stateContext.cuSeqlensDim0 = t.seqNum + 1;
    stateContext.dataType = plan.half ? optiling::GDN_FWD_H_DTYPE_FP16 : optiling::GDN_FWD_H_DTYPE_BF16;
    stateContext.gDataType = stateContext.stateDataType = optiling::GDN_FWD_H_DTYPE_FP32;
    stateContext.useInitialState = plan.recurrent.tiling.useInitialState;
    stateContext.useGk = true;
    stateContext.storeFinalState = t.outputFinalState;
    stateContext.chunkSize = t.chunkSize;
    stateContext.aicCoreNum = blockDim;
    size_t stateBytes = 0;
    uint32_t stateBlocks = 0;
    optiling::ChunkGatedDeltaRuleFwdHTilingProcessor(stateContext).Process(t.state, stateBlocks, stateBytes);
    TORCH_CHECK(stateBlocks == blockDim, "chunk_kda_fwd_direct: inconsistent state block dim");

    auto &f = plan.finalize.tiling;
    f.batch = t.batch;
    f.seqNum = t.seqNum;
    f.seqLen = t.seqlen;
    f.valueHeadNum = f.headsPerPartition = t.vHeadNum;
    f.totalChunks = t.totalChunks;
    f.usedCoreNum = blockDim;
    f.isVarLen = t.isVarLen;
    f.outputSequenceMajor = true;
    return sysWorkspace + AlignUp(std::max<uint64_t>({prepareEnd, postEnd, phaseBase + stateBytes, outputEnd}));
}

void CheckTensor(const at::Tensor &x, const char *name, const at::Tensor &q, at::IntArrayRef shape,
                 at::ScalarType dtype, bool allowFloat = false)
{
    TORCH_CHECK(x.device() == q.device(), "chunk_kda_fwd: ", name, " must be on ", q.device(),
                ", got ", x.device());
    TORCH_CHECK(x.scalar_type() == dtype || (allowFloat && x.scalar_type() == at::kFloat),
                "chunk_kda_fwd: ", name, " must be ", dtype, allowFloat ? " or Float" : "",
                ", got ", x.scalar_type());
    TORCH_CHECK(x.sizes() == shape, "chunk_kda_fwd: ", name, " must have shape ", shape, ", got ", x.sizes());
}

Shape CheckInputs(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                 const at::Tensor &beta, c10::string_view layout, at::IntArrayRef cu, at::IntArrayRef indices,
                  bool precomputed, int64_t chunkSize)
{
    const bool packed = layout == "TND" || layout == "NTD";
    const bool sequenceMajor = layout == "BSND" || layout == "TND";
    TORCH_CHECK(packed || layout == "BNSD" || layout == "BSND",
                "chunk_kda_fwd: layout must be BSND, BNSD, TND or NTD, got ", layout);
    TORCH_CHECK(q.dim() == (packed ? 3 : 4) && v.dim() == q.dim(),
                "chunk_kda_fwd: q and v ranks must match ", layout, ", got ", q.dim(), " and ", v.dim());
    const int64_t headAxis = q.dim() - (sequenceMajor ? 2 : 3);
    const int64_t batch = packed ? 1 : q.size(0);
    const int64_t tokens = q.size(sequenceMajor ? -3 : -2);
    const int64_t hk = q.size(headAxis);
    const int64_t hv = v.size(headAxis);
    if (precomputed) {
        TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                        g.is_contiguous() && beta.is_contiguous(),
                    "chunk_kda_fwd_direct: BNSD inputs must be contiguous");
        TORCH_CHECK(chunkSize == CHUNK || chunkSize == 128, "chunk_kda_fwd_direct: chunk_size must be 64 or 128");
        TORCH_CHECK(q.size(-1) == DIM && (v.size(-1) == DIM || v.size(-1) == 256),
                    "chunk_kda_fwd_direct: K must be 128 and V must be 128 or 256");
    } else {
        TORCH_CHECK(chunkSize == CHUNK, "chunk_kda_fwd: chunk_size must be 64, got ", chunkSize);
        TORCH_CHECK(q.size(-1) == DIM && v.size(-1) == DIM, "chunk_kda_fwd: K and V must be 128, got ",
                    q.size(-1), " and ", v.size(-1));
    }
    TORCH_CHECK(hk > 0 && hv > 0 && hv % hk == 0 && (precomputed || hv / hk <= MAX_GROUP),
                "chunk_kda_fwd: HV must be 1..16 times HK, got HV=", hv, ", HK=", hk);
    TORCH_CHECK(batch > 0 && tokens > 0 && tokens <= UINT32_MAX && hv <= UINT32_MAX / batch,
                "chunk_kda_fwd: invalid batch, token or head count for tiling, got ", v.sizes());
    const auto dtype = precomputed && q.scalar_type() == at::kHalf ? at::kHalf : at::kBFloat16;
    auto valueShape = q.sizes().vec();
    valueShape[headAxis] = hv;
    CheckTensor(q, "q", q, q.sizes(), dtype);
    CheckTensor(k, "k", q, q.sizes(), dtype);
    CheckTensor(g, precomputed ? "gk" : "g", q, valueShape, precomputed ? at::kFloat : at::kBFloat16, true);
    valueShape.back() = v.size(-1);
    CheckTensor(v, "v", q, valueShape, dtype);
    valueShape.pop_back();
    CheckTensor(beta, "beta", q, valueShape, precomputed ? at::kFloat : at::kBFloat16, true);

    Shape shape{batch, tokens, hk, hv, batch, (tokens + chunkSize - 1) / chunkSize, packed, sequenceMajor};
    if (cu.empty()) {
        TORCH_CHECK(indices.empty(), "chunk_kda_fwd: chunk_indices requires cu_seqlens");
    } else {
        TORCH_CHECK(batch == 1 && cu.size() >= 2 && cu.front() == 0 && cu.back() == tokens,
                    "chunk_kda_fwd: cu_seqlens requires B=1 and boundaries from 0 to T=", tokens);
        shape.sequences = cu.size() - 1;
        shape.chunks = 0;
        shape.metadata.assign(cu.begin(), cu.end());
        for (int64_t i = 0; i < shape.sequences; ++i) {
            TORCH_CHECK(cu[i + 1] >= cu[i] && cu[i + 1] <= tokens,
                        "chunk_kda_fwd: invalid cu_seqlens at sequence ", i);
            const int64_t count = (cu[i + 1] - cu[i] + CHUNK - 1) / CHUNK;
            shape.counts.push_back(count);
            shape.chunks += count;
            for (int64_t j = 0; j < count; ++j) {
                shape.metadata.insert(shape.metadata.end(), {i, j});
            }
        }
        TORCH_CHECK(indices.empty() || indices == at::IntArrayRef(shape.metadata).slice(cu.size()),
                    "chunk_kda_fwd: chunk_indices must be the complete sequence-major (sequence, chunk) list");
    }
    TORCH_CHECK(shape.sequences <= UINT32_MAX / hv && shape.chunks <= UINT32_MAX / (batch * hv),
                "chunk_kda_fwd: sequence or chunk count exceeds 32-bit kernel indexing");
    return shape;
}

size_t BuildSchedule(Shape &shape, LaunchPlan &plan, DirectKdaTilingData *direct)
{
    using namespace optiling;
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "chunk_kda_fwd: cannot query NPU platform");
    const auto cores = platform->GetCoreNumAic();
    const auto sys = platform->GetLibApiWorkSpaceSize();
    const bool arch22 = platform->GetCurNpuArch() == NpuArch::DAV_2201;
    const bool varlen = !shape.counts.empty();
    auto &p = plan.prepare.tiling;
    p.batch = shape.batch;
    p.seqNum = shape.sequences;
    p.seqLen = shape.tokens;
    p.qkHeadNum = shape.hk;
    p.valueHeadNum = shape.hv;
    p.totalChunks = shape.chunks;
    p.isVarLen = varlen;
    p.inputSequenceMajor = shape.sequenceMajor && !(direct && shape.packed);
    plan.arch22 = arch22;
    if (direct) {
        return BuildDirectTiling(shape, plan, *direct, cores, sys);
    }
    ChunkKdaFwdPrepareScheduleContext pc{};
    pc.batch = shape.batch;
    pc.qkHeadNum = shape.hk;
    pc.valueHeadNum = shape.hv;
    pc.chunksPerSequence = shape.chunks;
    pc.totalVarLenChunks = shape.chunks;
    pc.aicCoreNum = cores;
    pc.libApiWorkspaceBytes = sys;
    pc.isVarLen = varlen;
    pc.isArch22 = arch22;
    ChunkKdaFwdPrepareSchedule ps{};
    TORCH_CHECK(ChunkKdaFwdPrepareTilingProcessor(pc).Process(ps), "chunk_kda_fwd: invalid Prepare schedule");
    p.usedCoreNum = ps.usedCoreNum;
    p.headsPerPartition = ps.headsPerPartition;

    // Prepare expands the K heads to HV. FwdH consumes all intermediates in BNSD.
    ChunkFwdHTilingContext hc{};
    hc.seqlen = shape.tokens;
    hc.kNumHead = hc.vNumHead = shape.hv;
    hc.kHeadDim = hc.vHeadDim = DIM;
    hc.shapeBatchDim = shape.batch;
    hc.hasCuSeqlens = varlen;
    hc.cuSeqlensDim0 = shape.sequences + 1;
    hc.useInitialState = plan.recurrent.tiling.useInitialState;
    hc.storeFinalState = plan.recurrent.tiling.storeFinalState;
    hc.chunkSize = CHUNK;
    hc.aicCoreNum = cores;
    hc.libApiWorkSpaceSize = sys;
    hc.spreadChainsAllowed = arch22;
    // Both kernels consume the same per-core head ranges. Weight the ranges
    // by actual chunks to avoid assigning a long tail to a single core.
    if (varlen) {
        hc.seqChunkCounts = shape.counts.data();
        hc.seqCount = shape.sequences;
    }
    ChunkFwdHPlainTilingData ht{};
    size_t hBytes = 0;
    ChunkFwdHTilingProcessor(hc).Process(ht, plan.recurrentBlocks, hBytes);
    auto &r = plan.recurrent.tiling;
    r.batch = ht.batch;
    r.seqlen = ht.seqlen;
    r.kNumHead = ht.kNumHead;
    r.vNumHead = ht.vNumHead;
    r.kHeadDim = ht.kHeadDim;
    r.vHeadDim = ht.vHeadDim;
    r.chunkSize = ht.chunkSize;
    r.shapeBatch = ht.shapeBatch;
    r.tokenBatch = ht.tokenBatch;
    r.vWorkspaceOffset = ht.vWorkspaceOffset;
    r.vUpdateWorkspaceOffset = ht.vUpdateWorkspaceOffset;
    r.kDecayWorkspaceOffset = ht.kDecayWorkspaceOffset;
    r.hWorkspaceOffset = ht.hWorkspaceOffset;
    r.isVariedLen = varlen;
    r.coreBoundCount = ht.coreBoundCount;
    shape.metadata.insert(shape.metadata.end(), ht.coreTaskBounds, ht.coreTaskBounds + ht.coreBoundCount);
    plan.denseT16 = arch22 && !varlen && shape.batch * shape.hv <= 2 * plan.recurrentBlocks;

    ChunkKdaFwdFinalizeScheduleContext fc{};
    fc.batch = shape.batch;
    fc.valueHeadNum = shape.hv;
    fc.chunksPerSequence = shape.chunks;
    fc.totalVarLenChunks = shape.chunks;
    fc.aicCoreNum = cores;
    fc.libApiWorkspaceBytes = sys;
    fc.headGroupSize = arch22 ? 1 : 0;
    fc.isVarLen = varlen;
    ChunkKdaFwdFinalizeSchedule fs{};
    TORCH_CHECK(ChunkKdaFwdFinalizeTilingProcessor(fc).Process(fs), "chunk_kda_fwd: invalid Finalize schedule");
    auto &f = plan.finalize.tiling;
    f.batch = p.batch;
    f.seqNum = p.seqNum;
    f.seqLen = p.seqLen;
    f.valueHeadNum = p.valueHeadNum;
    f.totalChunks = p.totalChunks;
    f.usedCoreNum = fs.usedCoreNum;
    f.headsPerPartition = fs.headsPerPartition;
    f.isVarLen = varlen;
    f.outputSequenceMajor = true;
    // Match the Finalize tiler's minimum work per core for the A5 input mover.
    plan.useInputMover = !arch22 && fs.headsPerPartition == f.valueHeadNum &&
                         fs.chunkWorkItems / fs.usedCoreNum >= (varlen ? 8 : 4);
    return std::max<size_t>({ps.workspaceBytes, hBytes, fs.workspaceBytes});
}

at::Tensor CopyMetadata(const Shape &shape, LaunchPlan &plan, const at::Device &device)
{
    if (shape.metadata.empty()) {
        return {};
    }
    // One transfer for cu_seqlens, canonical chunk indices and optional per-core bounds.
    auto host = at::empty({static_cast<int64_t>(shape.metadata.size())},
                          at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    std::copy(shape.metadata.begin(), shape.metadata.end(), host.data_ptr<int64_t>());
    auto data = host.to(device, true);
    auto *cu = data.data_ptr<int64_t>();
    auto *ci = cu + shape.sequences + 1;
    auto &p = plan.prepare;
    auto &r = plan.recurrent;
    auto &f = plan.finalize;
    p.cuSeqlens = r.cuSeqlens = f.cuSeqlens = reinterpret_cast<uint8_t *>(cu);
    p.chunkIndices = r.chunkIndices = f.chunkIndices = reinterpret_cast<uint8_t *>(ci);
    if (r.tiling.coreBoundCount) {
        r.tiling.coreBoundsGm = ci + 2 * shape.chunks;
    }
    return data;
}

std::vector<int64_t> OutputShape(const Shape &shape, std::initializer_list<int64_t> dims)
{
    std::vector<int64_t> sizes;
    if (!shape.packed) {
        sizes.push_back(shape.batch);
    }
    sizes.insert(sizes.end(), dims);
    return sizes;
}

DirectOutputs MakeOutputs(const at::Tensor &q, const Shape &shape, int64_t vdim,
                          int64_t chunkSize, bool outputFinalState, bool needQg)
{
    const auto empty = [&](std::initializer_list<int64_t> dims) {
        return at::empty(OutputShape(shape, dims), q.options());
    };
    const auto hv = shape.hv;
    const auto seqlen = shape.tokens;
    return {
        empty({seqlen, hv, vdim}),
        outputFinalState ? at::empty({shape.sequences, hv, DIM, vdim}, q.options().dtype(at::kFloat)) : at::Tensor{},
        empty({hv, seqlen, chunkSize}),
        empty({hv, seqlen, chunkSize}),
        empty({hv, seqlen, DIM}),
        empty({hv, seqlen, vdim}),
        needQg ? empty({hv, seqlen, DIM}) : at::Tensor{},
        empty({hv, seqlen, DIM}),
        empty({hv, seqlen, vdim}),
        empty({shape.chunks, hv, DIM, vdim}),
    };
}

template <bool Precomputed>
Result ChunkKdaFwd(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                   const at::Tensor &beta, double scale, int64_t chunkSize, c10::string_view layout,
                   const OptionalTensor &initial, bool storeFinal, at::OptionalIntArrayRef cu,
                   at::OptionalIntArrayRef indices, bool safeGate, c10::optional<double> lowerBound,
                   bool useGate, const OptionalTensor &aLog, const OptionalTensor &dtBias, bool save,
                   bool returnStates, bool stateVFirst, c10::optional<double> epsilonArg, bool normalize,
                   bool sigmoid, bool allowNeg, c10::optional<bool> exp2Arg, const OptionalTensor &qHatOut,
                   const OptionalTensor &kHatOut, const OptionalTensor &qRstdOut, const OptionalTensor &kRstdOut,
                   const OptionalTensor &betaEffOut)
{
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "chunk_kda_fwd: scale must be finite, got ", scale);
    Shape shape = CheckInputs(q, k, v, g, beta, layout, cu.value_or(at::IntArrayRef{}),
                             indices.value_or(at::IntArrayRef{}), Precomputed, chunkSize);
    const double epsilon = epsilonArg.value_or(DEFAULT_EPSILON);
    const bool useExp2 = exp2Arg.value_or(true);
    TORCH_CHECK(std::isfinite(static_cast<float>(epsilon)) && static_cast<float>(epsilon) > 0,
                "chunk_kda_fwd: epsilon must be positive and finite, got ", epsilon);
    TORCH_CHECK(!allowNeg || sigmoid,
                "chunk_kda_fwd: allow_neg_eigval requires use_beta_sigmoid_in_kernel");
    const bool switches = normalize || sigmoid || !useExp2 || epsilon != DEFAULT_EPSILON;
    const bool hasEmpty = std::find(shape.counts.begin(), shape.counts.end(), 0) != shape.counts.end();
    const bool single = Precomputed || hasEmpty || (!switches && shape.hv * shape.chunks < THREE_STAGE_MIN_WORK);
    const bool exportAux = qHatOut || kHatOut || qRstdOut || kRstdOut || betaEffOut;
    TORCH_CHECK(!single || !exportAux, "chunk_kda_fwd: optional saved outputs require the three-stage path");
    TORCH_CHECK(!hasEmpty || !switches, "chunk_kda_fwd: three-stage switches require nonempty sequences");
    const float lower = lowerBound.value_or(-5.0);
    TORCH_CHECK(useGate == aLog.has_value() && (useGate || !dtBias),
                "chunk_kda_fwd: use_gate_in_kernel requires A_log, and must be enabled with A_log or dt_bias");
    TORCH_CHECK(single || useGate || !safeGate,
                "chunk_kda_fwd: the three-stage path requires use_gate_in_kernel with safe_gate");
    TORCH_CHECK(!useGate || !safeGate || (lower >= -5.0F && lower < 0.0F),
                "chunk_kda_fwd: safe_gate requires lower_bound in [-5, 0), got ", lower);
    if (aLog) {
        CheckTensor(*aLog, "A_log", q, {shape.hv}, at::kFloat);
    }
    if (dtBias) {
        CheckTensor(*dtBias, "dt_bias", q, {shape.hv * DIM}, at::kFloat);
    }
    const std::vector<int64_t> stateShape{shape.sequences, shape.hv, DIM, v.size(-1)};
    if (initial) {
        TORCH_CHECK(!Precomputed || initial->is_contiguous(), "initial_state must be contiguous");
        CheckTensor(*initial, "initial_state", q, stateShape, at::kFloat);
    }
    const c10::OptionalDeviceGuard guard(q.device());
    if (exportAux) {
        // All five slots are head-major even for sequence-major inputs.
        std::vector<at::Tensor> live{q, k, v, g, beta};
        for (const auto *input : {&initial, &aLog, &dtBias}) {
            if (*input) {
                live.push_back(**input);
            }
        }
        const auto checkOut = [&](const OptionalTensor &x, const char *name, at::IntArrayRef sizes,
                                  at::ScalarType dtype) {
            if (x) {
                CheckTensor(*x, name, q, sizes, dtype);
                TORCH_CHECK(x->is_contiguous(), "chunk_kda_fwd: ", name, " must be contiguous");
                for (const auto &t : live) {
                    at::assert_no_overlap(*x, t);
                }
                live.push_back(*x);
            }
        };
        const auto qkShape = OutputShape(shape, {shape.hk, shape.tokens, DIM});
        const auto rstdShape = OutputShape(shape, {shape.hk, shape.tokens});
        checkOut(qHatOut, "q_hat_out", qkShape, at::kBFloat16);
        checkOut(kHatOut, "k_hat_out", qkShape, at::kBFloat16);
        checkOut(qRstdOut, "q_rstd_out", rstdShape, at::kFloat);
        checkOut(kRstdOut, "k_rstd_out", rstdShape, at::kFloat);
        checkOut(betaEffOut, "beta_eff_out", OutputShape(shape, {shape.hv, shape.tokens}), at::kFloat);
    }
    auto outputs = MakeOutputs(q, shape, v.size(-1), chunkSize, storeFinal, single || save || exportAux);
    auto &[out, final, aqk, akk, w, u, qg, kg, vNew, h] = outputs;
    auto gk = Precomputed ? g : at::empty(w.sizes(), q.options().dtype(at::kFloat));

    if (!q.is_meta()) {
        LaunchPlan plan{};
        DirectKdaTilingData tiling{};
        tiling.chunkSize = chunkSize;
        tiling.kHeadDim = DIM;
        tiling.vHeadDim = v.size(-1);
        tiling.safeGate = safeGate;
        tiling.hasInitialState = !Precomputed && initial.has_value();
        plan.half = q.scalar_type() == at::kHalf;
        auto &p = plan.prepare;
        auto &r = plan.recurrent;
        p.tiling.scale = scale;
        p.tiling.epsilon = epsilon;
        p.tiling.useExp2 = useExp2;
        p.tiling.normMode = normalize ? CHUNK_KDA_FWD_PREPARE_NORM_L2 : CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY;
        p.tiling.betaMode = !sigmoid ? CHUNK_KDA_FWD_PREPARE_BETA_RAW :
                            allowNeg ? CHUNK_KDA_FWD_PREPARE_BETA_TWO_SIGMOID : CHUNK_KDA_FWD_PREPARE_BETA_SIGMOID;
        p.tiling.lowerBound = lower;
        p.tiling.hasDtBias = dtBias.has_value();
        p.tiling.gateMode = !useGate ? CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP :
                            safeGate ? CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID : CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS;
        p.tiling.outputMode = save || exportAux ? CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE :
                                                CHUNK_KDA_FWD_PREPARE_OUTPUT_FORWARD;
        plan.gateFp32 = g.scalar_type() == at::kFloat;
        plan.betaFp32 = beta.scalar_type() == at::kFloat;
        r.tiling.useInitialState = initial.has_value();
        r.tiling.storeFinalState = storeFinal;
        const auto bytes = BuildSchedule(shape, plan, single ? &tiling : nullptr);
        if (single && !Precomputed) {
            const auto options = optiling::arch35::ConfigureChunkKdaFwdArch35(
                !plan.arch22, true, plan.gateFp32, useGate, useGate, safeGate, tiling.isVarLen,
                shape.tokens, shape.hv, CHUNK, DIM, DIM, save, true, true);
            tiling.computeGateInPrepare = options.computeGateInPrepare;
            tiling.fusePostWu = options.fusePostWu;
        }
        // On A2 the no-state FwdH specialization can lose a chunk when neither
        // end of a chain has a state tensor. Complete the last update into scratch.
        // Finalize runs afterwards on the same stream and overwrites all of out.
        if (!single && plan.arch22 && !initial && !storeFinal) {
            r.tiling.storeFinalState = true;
            const size_t stateBytes = shape.sequences * shape.hv * DIM * DIM * sizeof(float);
            final = out.nbytes() >= stateBytes ? out : at::empty(stateShape, q.options().dtype(at::kFloat));
        }
        auto workspace = at::empty({static_cast<int64_t>(bytes)}, q.options().dtype(at::kByte));
        auto metadata = CopyMetadata(shape, plan, q.device());
        const bool aux = exportAux || (!single && save && plan.arch22);
        auto qgScaled = single ? at::Tensor{} : at::empty_like(w);
        const auto saved = [&](const OptionalTensor &slot, std::initializer_list<int64_t> dims,
                               at::ScalarType dtype) {
            return slot ? *slot : aux ? at::empty(OutputShape(shape, dims), q.options().dtype(dtype)) : at::Tensor{};
        };
        auto qHat = saved(qHatOut, {shape.hk, shape.tokens, DIM}, at::kBFloat16);
        auto kHat = saved(kHatOut, {shape.hk, shape.tokens, DIM}, at::kBFloat16);
        auto qRstd = saved(qRstdOut, {shape.hk, shape.tokens}, at::kFloat);
        auto kRstd = saved(kRstdOut, {shape.hk, shape.tokens}, at::kFloat);
        auto betaEff = saved(betaEffOut, {shape.hv, shape.tokens}, at::kFloat);
        auto state = initial ? initial->contiguous() : at::Tensor{};
        if (single && stateVFirst && initial) {
            state = state.transpose(-1, -2).contiguous();
        }

        // The fused kernel always consumes head-major beta. It reads BSND
        // matrices directly, but packed TND is lowered to NTD as in ACLNN.
        const auto fusedInput = [single, &shape](const at::Tensor &x) {
            return (single && shape.packed && shape.sequenceMajor ? x.transpose(0, 1) : x).contiguous();
        };
        const auto qIn = fusedInput(q);
        const auto kIn = fusedInput(k);
        const auto vIn = fusedInput(v);
        const auto gIn = fusedInput(g);
        const auto betaIn = (single && shape.sequenceMajor ? beta.transpose(-1, -2) : beta).contiguous();
        const auto logIn = aLog ? aLog->contiguous() : at::Tensor{};
        const auto biasIn = dtBias ? dtBias->contiguous() : at::Tensor{};
        p.q = Ptr(qIn);
        p.k = Ptr(kIn);
        p.v = Ptr(vIn);
        p.rawGate = Precomputed ? nullptr : Ptr(gIn);
        p.beta = Ptr(betaIn);
        p.aLog = Ptr(logIn);
        p.dtBias = Ptr(biasIn);
        p.gk = Ptr(gk);
        p.aqk = Ptr(aqk);
        p.akk = Ptr(akk);
        p.w = Ptr(w);
        p.u = Ptr(u);
        p.qg = Ptr(qg);
        p.kg = Ptr(kg);
        p.qgScaled = Ptr(qgScaled);
        p.qHat = Ptr(qHat);
        p.kHat = Ptr(kHat);
        p.qRstd = Ptr(qRstd);
        p.kRstd = Ptr(kRstd);
        p.betaEff = Ptr(betaEff);
        p.workspace = Ptr(workspace);
        r.k = p.kg;
        r.w = p.w;
        r.u = p.u;
        r.gk = p.gk;
        r.initialState = Ptr(state);
        r.h = Ptr(h);
        r.vNew = Ptr(vNew);
        r.finalState = Ptr(final);
        r.workspace = p.workspace;
        auto &f = plan.finalize;
        f.tiling.stateVFirst = !single && stateVFirst;
        f.qgScaled = p.qgScaled;
        f.aqk = p.aqk;
        f.vNew = r.vNew;
        f.h = r.h;
        f.attnOut = Ptr(out);

        // Keep storage alive while torch_npu queues the launches on the caller's stream.
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        std::vector<at::Tensor> buffers{qIn, kIn, vIn, gIn, betaIn, state, logIn, biasIn,
                                        workspace, metadata, qgScaled, qHat, kHat, qRstd,
                                        kRstd, betaEff, gk, aqk, akk, w, u, qg, kg, vNew, h, final, out};
        auto launch = [plan, stream, single, tiling, buffers = std::move(buffers)]() -> int {
            (void)buffers;
            if (!single) {
                LaunchThreeStages(plan, stream);
            } else if (plan.half) {
                LaunchStages<half, float>(plan, tiling, stream);
            } else if (plan.betaFp32) {
                LaunchStages<bfloat16_t, float>(plan, tiling, stream);
            } else {
                LaunchStages<bfloat16_t, bfloat16_t>(plan, tiling, stream);
            }
            return 0;
        };
        at_npu::native::OpCommand::RunOpApi("ChunkKdaFwdDirect", launch);
        if (single && stateVFirst) {
            if (storeFinal) {
                final = final.transpose(-1, -2).contiguous();
            }
            if (save || returnStates) {
                h = h.transpose(-1, -2).contiguous();
            }
        }
    }
    return {out, storeFinal ? OptionalTensor(final) : c10::nullopt, !useGate || save ? OptionalTensor(gk) : c10::nullopt,
            aqk, akk, save ? OptionalTensor(w) : c10::nullopt, save ? OptionalTensor(u) : c10::nullopt,
            save ? OptionalTensor(qg) : c10::nullopt, save ? OptionalTensor(kg) : c10::nullopt,
            save ? OptionalTensor(vNew) : c10::nullopt, save || returnStates ? OptionalTensor(h) : c10::nullopt, initial};
}

using DirectReturn = std::tuple<
    at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>>;

DirectReturn ChunkKdaFwdDirect(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, double scale, int64_t chunkSize,
    const OptionalTensor &initialState, bool outputFinalState, bool safeGate)
{
    // The original dense BNSD interface takes a prefix sum and exports all intermediate results.
    auto [out, final, gate, aqk, akk, w, u, qg, kg, vNew, h, state] = ChunkKdaFwd<true>(
        q, k, v, gk, beta, scale, chunkSize, "BNSD", initialState, outputFinalState,
        {}, {}, safeGate, {}, false, {}, {}, true, true, false, {}, false, false, false, true,
        {}, {}, {}, {}, {});
    return {out, final, *gate, aqk, akk, *w, *u, *qg, *kg, *vNew, *h, state};
}

} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_fwd_direct(Tensor q, Tensor k, Tensor v, Tensor gk, Tensor beta, "
          "float scale, int chunk_size, *, Tensor? initial_state=None, bool output_final_state=True, "
          "bool safe_gate=False) "
          "-> (Tensor, Tensor?, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)");
    m.def("chunk_kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, int chunk_size=64, "
          "*, str layout='BSND', Tensor(a)? initial_state=None, bool output_final_state=False, "
          "int[]? cu_seqlens=None, int[]? chunk_indices=None, bool safe_gate=False, float? lower_bound=None, "
          "bool use_gate_in_kernel=False, Tensor? A_log=None, Tensor? dt_bias=None, bool disable_recompute=False, "
          "bool return_intermediate_states=False, bool state_v_first=False, float? epsilon=1e-6, "
          "bool use_qk_l2norm_in_kernel=False, bool use_beta_sigmoid_in_kernel=False, "
          "bool allow_neg_eigval=False, bool? use_exp2=True, Tensor(b!)? q_hat_out=None, "
          "Tensor(c!)? k_hat_out=None, Tensor(d!)? q_rstd_out=None, Tensor(e!)? k_rstd_out=None, "
          "Tensor(f!)? beta_eff_out=None) "
          "-> (Tensor, Tensor?, Tensor?, Tensor, Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor(a)?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirect);
    m.impl("chunk_kda_fwd", ChunkKdaFwd<false>);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirect);
    m.impl("chunk_kda_fwd", ChunkKdaFwd<false>);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
