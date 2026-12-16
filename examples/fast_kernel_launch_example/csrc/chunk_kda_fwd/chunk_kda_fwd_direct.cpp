/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

// Match the target-specific options of the existing Prepare and Finalize kernels.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#define CHUNK_KDA_PREPARE_RUNTIME_KEYS 1
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define ENABLE_CV_COMM_VIA_SSBUF true
#endif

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

// The common header selects Prepare, PostWu, Finalize and FwdH for the target architecture.
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_common.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/arch35/chunk_kda_fwd_tiling_impl.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_struct.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vector.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_cube.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_vec.h"
#else
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_fwd_h.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_kernel.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_cube.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_vec.h"
#endif
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling_processor.h"

namespace ascend_ops::ChunkKdaFwdDirect {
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
    bool storeFinalState;
    bool storeVNew;
    bool storeH;
    bool useDenseFwdH;
    bool isVarLen;
    bool safeGate;
    bool inputSequenceMajor;
    bool fusePostWu;
    bool fusePostWuIntoFwdH;
    bool computeGateInPrepare;
    bool hasALog;
    bool hasDtBias;
    bool useGateInKernel;
    bool storeQG;
    float lowerBound;
    int64_t inputRank;
    int64_t gateDataType;
    int64_t gateUsedCoreNum;
    int64_t prepareUsedCoreNum;
    int64_t prepareAqkFp32Offset;
    int64_t prepareAkkFp32Offset;
    int64_t prepareScratchOffset;
    int64_t postWuUsedCoreNum;
    int64_t postWuScratchOffset;
    int64_t vWorkspaceOffset;
    int64_t vUpdateWorkspaceOffset;
    int64_t kDecayWorkspaceOffset;
    int64_t hWorkspaceOffset;
    int64_t numSeqWorkspaceOffset;
    int64_t numChunksWorkspaceOffset;
    int64_t fwdHWorkspaceBaseOffset;
    int64_t outputUsedCoreNum;
    int64_t outputScratchOffset;
};

struct DirectOutputs {
    at::Tensor attnOut;
    at::Tensor finalState;
    at::Tensor gk;
    at::Tensor aqk;
    at::Tensor akk;
    at::Tensor w;
    at::Tensor u;
    at::Tensor qg;
    at::Tensor kg;
    at::Tensor vNew;
    at::Tensor h;
};

uint64_t AlignUp(uint64_t value)
{
    return (value + WORKSPACE_ALIGN - 1) / WORKSPACE_ALIGN * WORKSPACE_ALIGN;
}

struct LaunchPlan {
    DirectKdaTilingData direct{};
    KdaPrepare::PrepareKernelArgs prepare{};
    GDN::FwdHKernelArgs fwdH{};
    KdaFinalize::FinalizeArgs finalize{};
    uint32_t fwdHBlocks = 0;
    bool gateFp32 = false;
    bool betaFp32 = false;
    bool arch22 = false;
    bool denseT16 = false;
    bool useInputMover = false;
};

uint8_t *Ptr(const at::Tensor &t)
{
    return t.defined() ? static_cast<uint8_t *>(t.data_ptr()) : nullptr;
}

using KdaPrepare::PrepareKernelArgs;
using KdaPrepare::OutputMode;

// Same policy keys as chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare.cpp.
template <typename G, typename B, uint32_t Norm, uint32_t Gate, uint32_t Beta = 0, bool Exp2 = false,
          OutputMode Mode = OutputMode::Forward>
__global__ __aicore__ void PrepareKernel(PrepareKernelArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(args.workspace);
    args.workspace = AscendC::GetUserWorkspace(args.workspace);
#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
    KdaPrepare::Arch22::Run<Norm, Gate, G, B>(args);
#elif defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    using namespace KdaPrepare;
    using Policy = PrepareCompilePolicy<static_cast<QkNormMode>(Norm), static_cast<BetaMode>(Beta),
                                        static_cast<GateMode>(Gate), Exp2,
                                        Gate == CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID, Mode>;
    RunPrepare<G, B, Policy>(args);
#endif
}

template <typename G, typename B, uint32_t Norm, uint32_t Gate, uint32_t Beta, bool Exp2>
void LaunchMode(const PrepareKernelArgs &args, aclrtStream stream)
{
    const auto blocks = args.tiling.usedCoreNum;
    if (args.tiling.outputMode == CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE) {
        PrepareKernel<G, B, Norm, Gate, Beta, Exp2, OutputMode::Save><<<blocks, nullptr, stream>>>(args);
    } else {
        PrepareKernel<G, B, Norm, Gate, Beta, Exp2, OutputMode::Forward><<<blocks, nullptr, stream>>>(args);
    }
}

template <typename G, typename B, uint32_t Norm, uint32_t Gate>
void LaunchGate(const LaunchPlan &plan, aclrtStream stream)
{
    const auto &args = plan.prepare;
    // __NPU_ARCH__ is only defined during device compilation. The host uses the queried architecture.
    if (plan.arch22) {
        PrepareKernel<G, B, Norm, Gate><<<args.tiling.usedCoreNum, nullptr, stream>>>(args);
        return;
    }
#if !defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
    using Launcher = void (*)(const PrepareKernelArgs &, aclrtStream);
    static constexpr Launcher launch[3][2] = {
        {LaunchMode<G, B, Norm, Gate, 0, false>, LaunchMode<G, B, Norm, Gate, 0, true>},
        {LaunchMode<G, B, Norm, Gate, 1, false>, LaunchMode<G, B, Norm, Gate, 1, true>},
        {LaunchMode<G, B, Norm, Gate, 2, false>, LaunchMode<G, B, Norm, Gate, 2, true>},
    };
    launch[args.tiling.betaMode][args.tiling.useExp2](args, stream);
#endif
}

template <typename G, typename B, uint32_t Norm>
void LaunchNorm(const LaunchPlan &plan, aclrtStream stream)
{
    switch (plan.prepare.tiling.gateMode) {
        case CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS:
            return LaunchGate<G, B, Norm, CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS>(plan, stream);
        case CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID:
            return LaunchGate<G, B, Norm, CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID>(plan, stream);
        default:
            return LaunchGate<G, B, Norm, CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP>(plan, stream);
    }
}

template <typename G, typename B>
void LaunchTypedPrepare(const LaunchPlan &plan, aclrtStream stream)
{
    if (plan.prepare.tiling.normMode == CHUNK_KDA_FWD_PREPARE_NORM_L2) {
        return LaunchNorm<G, B, CHUNK_KDA_FWD_PREPARE_NORM_L2>(plan, stream);
    }
    LaunchNorm<G, B, CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY>(plan, stream);
}

template <bool StoreFinal, bool DenseT16, bool StateVFirst, bool Exp2>
__global__ __aicore__ void KdaFwdHKernel(GDN::FwdHKernelArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(args.workspace);
    args.workspace = AscendC::GetUserWorkspace(args.workspace);
    using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::KEY_GK, Exp2, true, StoreFinal, DenseT16>;
    if ASCEND_IS_AIC {
        if (args.tiling.useInitialState || StoreFinal || args.tiling.seqlen > GDN::FWD_H_CHUNK) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            GDN::ChunkFwdHCubeArch35<Policy, StateVFirst> cube;
#else
            AscendC::TPipe pipe;
            GDN::ChunkFwdHCubeArch22<Policy, StateVFirst> cube;
#endif
            cube.Init(args);
            cube.Process();
        }
    }
    if ASCEND_IS_AIV {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        GDN::ChunkFwdHVecArch35<float, Policy, StateVFirst> vec;
#else
        AscendC::TPipe pipe;
        GDN::ChunkFwdHVecArch22<float, Policy, StateVFirst> vec;
#endif
        vec.Init(args);
        vec.Process();
    }
}

template <bool StoreFinal, bool DenseT16, bool Exp2>
void LaunchFwdHLayout(const LaunchPlan &plan, aclrtStream stream)
{
    if (plan.finalize.tiling.stateVFirst) {
        KdaFwdHKernel<StoreFinal, DenseT16, true, Exp2><<<plan.fwdHBlocks, nullptr, stream>>>(plan.fwdH);
    } else {
        KdaFwdHKernel<StoreFinal, DenseT16, false, Exp2><<<plan.fwdHBlocks, nullptr, stream>>>(plan.fwdH);
    }
}

template <bool StoreFinal, bool Exp2>
void LaunchFwdHTile(const LaunchPlan &plan, aclrtStream stream)
{
    if (plan.denseT16) {
        return LaunchFwdHLayout<StoreFinal, true, Exp2>(plan, stream);
    }
    LaunchFwdHLayout<StoreFinal, false, Exp2>(plan, stream);
}

__global__ __aicore__ void KdaFinalizeKernel(KdaFinalize::FinalizeArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    KdaFinalize::DispatchFinalize<false>(args);
}

__global__ __aicore__ void KdaFinalizeMoverKernel(KdaFinalize::FinalizeArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KdaFinalize::DispatchFinalize<true>(args);
}

void LaunchFwdH(const LaunchPlan &plan, aclrtStream stream)
{
    const bool storeFinal = plan.fwdH.tiling.storeFinalState;
    if (plan.prepare.tiling.useExp2) {
        return storeFinal ? LaunchFwdHTile<true, true>(plan, stream) : LaunchFwdHTile<false, true>(plan, stream);
    }
    return storeFinal ? LaunchFwdHTile<true, false>(plan, stream) : LaunchFwdHTile<false, false>(plan, stream);
}

void LaunchFinalize(const LaunchPlan &plan, aclrtStream stream)
{
    const auto blocks = plan.finalize.tiling.usedCoreNum;
    if (plan.useInputMover) {
        KdaFinalizeMoverKernel<<<blocks, nullptr, stream>>>(plan.finalize);
        return;
    }
    KdaFinalizeKernel<<<blocks, nullptr, stream>>>(plan.finalize);
}

void LaunchThreeStages(const LaunchPlan &plan, aclrtStream stream)
{
    if (plan.gateFp32) {
        plan.betaFp32 ? LaunchTypedPrepare<float, float>(plan, stream)
                      : LaunchTypedPrepare<float, bfloat16_t>(plan, stream);
    } else {
        plan.betaFp32 ? LaunchTypedPrepare<bfloat16_t, float>(plan, stream)
                      : LaunchTypedPrepare<bfloat16_t, bfloat16_t>(plan, stream);
    }
    LaunchFwdH(plan, stream);
    LaunchFinalize(plan, stream);
}

template <bool SAFE_GATE, typename T, typename BetaT = float>
__global__ __aicore__ void ChunkKdaPrepareDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR attnOut, KdaForward::ChunkKdaFwdAddresses addr, GM_ADDR workspace, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    AscendC::TPipe pipe;
    addr.qgScaled = userWorkspace;
    addr.uSeed = userWorkspace + tiling.outputScratchOffset;
    KdaForward::RunFrontEnd<SAFE_GATE, T, float, BetaT, DirectKdaTilingData, CHUNK, DIM, DIM>(
        q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens, chunkIndices,
        aqk, akk, addr, userWorkspace, tiling, pipe);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        if (tiling.useDenseFwdH) {
            KdaForward::arch35::ChunkKdaFwdFwdH<T, float, DirectKdaTilingData> fwdH;
            fwdH.Init(addr.gk, initialState, attnOut, addr.finalState, aqk, akk, addr.w, addr.u,
                      addr.qgScaled, addr.kg, addr.vNew, addr.h, tiling);
            fwdH.Process();
        }
    }
#endif
}

template <typename T>
__global__ __aicore__ void ChunkKdaFwdHDirectKernel(
    GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, KdaForward::ChunkKdaFwdAddresses addr,
    GM_ADDR workspace, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    KdaForward::RunFwdH<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(
        initialState, cuSeqlens, chunkIndices, addr, userWorkspace, tiling);
}

template <typename T, typename BetaT>
__global__ __aicore__ void ChunkKdaOutputDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initialState,
    KdaFinalize::FinalizeArgs args, GM_ADDR workspace, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        args.qgScaled = userWorkspace;
        KdaFinalize::RunFinalize<false, false, true>(args);
        return;
    }
#endif
    AscendC::TPipe pipe;
    KdaFinalize::RunChunkKdaOutput<T, float, BetaT>(
        q, k, v, gk, beta, initialState, args.cuSeqlens, args.chunkIndices,
        userWorkspace, args.aqk, args.vNew, args.h, args.attnOut, userWorkspace, tiling, pipe);
}

template <typename T, typename BetaT = float>
void LaunchStages(const LaunchPlan &plan, aclrtStream stream)
{
    const auto &p = plan.prepare;
    const auto &fwdH = plan.fwdH;
    const auto &f = plan.finalize;
    const auto &tiling = plan.direct;
    const auto blocks = tiling.prepareUsedCoreNum;
    KdaForward::ChunkKdaFwdAddresses addr{p.gk, fwdH.finalState, p.w, p.u, p.qg, p.kg, fwdH.vNew, fwdH.h};
    const auto prepare = [&](auto safeGate) {
        ChunkKdaPrepareDirectKernel<decltype(safeGate)::value, T, BetaT><<<blocks, nullptr, stream>>>(
            p.q, p.k, p.v, p.rawGate, p.beta, p.aLog, p.dtBias, fwdH.initialState, p.cuSeqlens,
            p.chunkIndices, p.aqk, p.akk, f.attnOut, addr, p.workspace, tiling);
    };
    if (tiling.safeGate) {
        prepare(std::true_type{});
    } else {
        prepare(std::false_type{});
    }
    if (tiling.useDenseFwdH) {
        return;
    }
    ChunkKdaFwdHDirectKernel<T><<<blocks, nullptr, stream>>>(
        fwdH.initialState, p.cuSeqlens, p.chunkIndices, addr, p.workspace, tiling);
    ChunkKdaOutputDirectKernel<T, BetaT><<<blocks, nullptr, stream>>>(
        p.q, p.k, p.v, p.gk, p.beta, fwdH.initialState, f, p.workspace, tiling);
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

DirectOutputs MakeOutputs(const Shape &shape, const at::TensorOptions &options,
                          bool storeFinal, bool needQg)
{
    const auto value = OutputShape(shape, {shape.hv, shape.tokens, DIM});
    const auto matrix = OutputShape(shape, {shape.hv, shape.tokens, CHUNK});
    const auto fp32 = options.dtype(at::kFloat);
    return {
        at::empty(OutputShape(shape, {shape.tokens, shape.hv, DIM}), options),
        storeFinal ? at::empty({shape.sequences, shape.hv, DIM, DIM}, fp32) : at::Tensor{},
        at::empty(value, fp32),
        at::empty(matrix, options),
        at::empty(matrix, options),
        at::empty(value, options),
        at::empty(value, options),
        needQg ? at::empty(value, options) : at::Tensor{},
        at::empty(value, options),
        at::empty(value, options),
        at::empty(OutputShape(shape, {shape.chunks, shape.hv, DIM, DIM}), options),
    };
}

// Both FwdH tilers consume the same head-major intermediates expanded by Prepare.
template <typename Context>
void SetFwdHInputs(Context &ctx, const Shape &shape, const LaunchPlan &plan, uint32_t cores)
{
    ctx.seqlen = shape.tokens;
    ctx.kNumHead = ctx.vNumHead = shape.hv;
    ctx.kHeadDim = ctx.vHeadDim = DIM;
    ctx.shapeBatchDim = shape.batch;
    ctx.hasCuSeqlens = !shape.counts.empty();
    ctx.cuSeqlensDim0 = ctx.hasCuSeqlens ? shape.sequences + 1 : 0;
    ctx.useInitialState = plan.fwdH.tiling.useInitialState;
    ctx.storeFinalState = plan.fwdH.tiling.storeFinalState;
    ctx.chunkSize = CHUNK;
    ctx.aicCoreNum = cores;
}

size_t BuildDirectSchedule(const Shape &shape, LaunchPlan &plan, uint32_t blockDim, size_t sysWorkspace, bool qIsBf16)
{
    auto &tiling = plan.direct;
    const uint64_t tokenHeadCount = static_cast<uint64_t>(shape.batch) * shape.hv * shape.tokens;
    const uint64_t dataBytes = sizeof(uint16_t);
    const uint64_t phaseBaseOffset = AlignUp(tokenHeadCount * DIM * dataBytes);
    // Only qgScaled survives from Prepare to Output. All other phases reuse the same space.
    const uint64_t aqkFp32Offset = 2 * phaseBaseOffset;
    const uint64_t matrixFp32Bytes = tokenHeadCount * CHUNK * sizeof(float);
    const uint64_t akkFp32Offset = AlignUp(aqkFp32Offset + matrixFp32Bytes);
    const uint64_t prepareScratchOffset = AlignUp(akkFp32Offset + matrixFp32Bytes);
    const uint64_t solvePipelineDepth = tiling.safeGate ? SOLVE_PIPELINE_DEPTH : 1;
    const uint64_t solveScratch = static_cast<uint64_t>(blockDim) * solvePipelineDepth *
                                  SOLVE_SCRATCH_SLOTS * CHUNK * CHUNK * sizeof(float);
    const uint64_t scoreScratch = static_cast<uint64_t>(blockDim) * SCORE_QUEUE_SLOTS *
                                  SCORE_SCRATCH_PLANES * CHUNK * DIM * dataBytes;
    const uint64_t prepareEnd = prepareScratchOffset + AlignUp(solveScratch) + scoreScratch;
    const uint64_t postScratchOffset = aqkFp32Offset;
    const uint64_t postScratchBytes = static_cast<uint64_t>(shape.batch) * shape.hv *
                                      shape.chunks * CHUNK * DIM * sizeof(float);
    const uint64_t postEnd = postScratchOffset + postScratchBytes;

    optiling::ChunkGatedDeltaRuleFwdHTilingContext stateContext{};
    SetFwdHInputs(stateContext, shape, plan, blockDim);
    stateContext.dataType = qIsBf16 ?
        optiling::GDN_FWD_H_DTYPE_BF16 : optiling::GDN_FWD_H_DTYPE_FP16;
    stateContext.gDataType = optiling::GDN_FWD_H_DTYPE_FP32;
    stateContext.stateDataType = optiling::GDN_FWD_H_DTYPE_FP32;
    stateContext.useG = false;
    stateContext.useGk = true;
    stateContext.libApiWorkSpaceSize = 0;
    ChunkGatedDeltaRuleFwdHTilingData stateTilingHost{};
    size_t stateWorkspaceSize = 0;
    uint32_t stateBlockDim = 0;
    optiling::ChunkGatedDeltaRuleFwdHTilingProcessor(stateContext).Process(
        stateTilingHost, stateBlockDim, stateWorkspaceSize);
    TORCH_CHECK(stateBlockDim == blockDim, "chunk_kda_fwd_direct: inconsistent state block dim");

    const uint64_t stateEnd = phaseBaseOffset + stateWorkspaceSize;
    const uint64_t outputElements = tokenHeadCount * DIM;
    const uint64_t outputEnd = phaseBaseOffset + 2 * outputElements * sizeof(float);
    const uint64_t userWorkspaceBytes = AlignUp(std::max({prepareEnd, postEnd, stateEnd, outputEnd}));

    tiling.batch = shape.batch;
    tiling.qHeadNum = shape.hk;
    tiling.vHeadNum = shape.hv;
    tiling.seqlen = shape.tokens;
    tiling.kHeadDim = DIM;
    tiling.vHeadDim = DIM;
    tiling.chunkSize = CHUNK;
    tiling.totalChunks = shape.chunks;
    tiling.scale = plan.prepare.tiling.scale;
    tiling.hasInitialState = plan.fwdH.tiling.useInitialState;
    tiling.storeFinalState = plan.fwdH.tiling.storeFinalState;
    tiling.gateUsedCoreNum = 2 * blockDim;
    tiling.storeQG = true;
    const auto config = optiling::arch35::ConfigureChunkKdaFwdArch35(
        !plan.arch22, qIsBf16, plan.gateFp32, tiling.hasALog, tiling.useGateInKernel, tiling.safeGate,
        tiling.isVarLen, tiling.seqlen, tiling.vHeadNum, CHUNK, DIM, DIM, tiling.storeQG,
        tiling.storeVNew, tiling.storeH);
    // The dense kernel can reuse a core across heads. Keep the original separate
    // state and output launches when there are more tasks than cores.
    tiling.useDenseFwdH = config.useDenseFwdH && tiling.batch * tiling.vHeadNum <= blockDim;
    tiling.computeGateInPrepare = config.computeGateInPrepare;
    tiling.fusePostWu = config.fusePostWu;
    tiling.prepareUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.prepareAqkFp32Offset = static_cast<int64_t>(aqkFp32Offset);
    tiling.prepareAkkFp32Offset = static_cast<int64_t>(akkFp32Offset);
    tiling.prepareScratchOffset = static_cast<int64_t>(prepareScratchOffset);
    tiling.postWuUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.postWuScratchOffset = static_cast<int64_t>(postScratchOffset);
    tiling.vWorkspaceOffset = stateTilingHost.vWorkspaceOffset;
    tiling.vUpdateWorkspaceOffset = stateTilingHost.vUpdateWorkspaceOffset;
    tiling.kDecayWorkspaceOffset = stateTilingHost.kDecayWorkspaceOffset;
    tiling.hWorkspaceOffset = stateTilingHost.hWorkspaceOffset;
    tiling.numSeqWorkspaceOffset = stateTilingHost.numSeqWorkspaceOffset;
    tiling.numChunksWorkspaceOffset = stateTilingHost.numChunksWorkspaceOffset;
    tiling.fwdHWorkspaceBaseOffset = static_cast<int64_t>(phaseBaseOffset);
    tiling.outputUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.outputScratchOffset = static_cast<int64_t>(phaseBaseOffset);

    plan.finalize.tiling.usedCoreNum = blockDim;
    plan.finalize.tiling.headsPerPartition = shape.hv;
    return sysWorkspace + userWorkspaceBytes;
}

void CheckTensor(const at::Tensor &x, const char *name, const at::Tensor &q, at::IntArrayRef shape,
                 at::ScalarType dtype, bool allowFloat = false)
{
    TORCH_CHECK(x.device() == q.device(), "chunk_kda_fwd_direct: ", name, " must be on ", q.device(),
                ", got ", x.device());
    TORCH_CHECK(x.scalar_type() == dtype || (allowFloat && x.scalar_type() == at::kFloat),
                "chunk_kda_fwd_direct: ", name, " must be ", dtype, allowFloat ? " or Float" : "",
                ", got ", x.scalar_type());
    TORCH_CHECK(x.sizes() == shape, "chunk_kda_fwd_direct: ", name, " must have shape ", shape, ", got ", x.sizes());
}

Shape CheckInputs(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                 const at::Tensor &beta, c10::string_view layout, at::IntArrayRef cu, at::IntArrayRef indices,
                 int64_t chunkSize)
{
    const bool packed = layout == "TND" || layout == "NTD";
    const bool sequenceMajor = layout == "BSND" || layout == "TND";
    TORCH_CHECK(packed || layout == "BNSD" || layout == "BSND",
                "chunk_kda_fwd_direct: layout must be BSND, BNSD, TND or NTD, got ", layout);
    TORCH_CHECK(q.dim() == (packed ? 3 : 4) && v.dim() == q.dim(),
                "chunk_kda_fwd_direct: q and v ranks must match ", layout, ", got ", q.dim(), " and ", v.dim());
    const int64_t headAxis = q.dim() - (sequenceMajor ? 2 : 3);
    const int64_t batch = packed ? 1 : q.size(0);
    const int64_t tokens = q.size(sequenceMajor ? -3 : -2);
    const int64_t hk = q.size(headAxis);
    const int64_t hv = v.size(headAxis);
    TORCH_CHECK(chunkSize == CHUNK, "chunk_kda_fwd_direct: chunk_size must be 64, got ", chunkSize);
    TORCH_CHECK(q.size(-1) == DIM && v.size(-1) == DIM, "chunk_kda_fwd_direct: K and V must be 128");
    TORCH_CHECK(hk > 0 && hv > 0 && hv % hk == 0 && hv / hk <= MAX_GROUP,
                "chunk_kda_fwd_direct: HV must be 1..16 times HK, got HV=", hv, ", HK=", hk);
    TORCH_CHECK(batch > 0 && tokens > 0 && tokens <= UINT32_MAX && hv <= UINT32_MAX / batch,
                "chunk_kda_fwd_direct: invalid batch, token or head count for tiling, got ", v.sizes());
    // Preserve the original dense FP16 regression with FP32 gate and beta.
    const bool fp16 = q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf && v.scalar_type() == at::kHalf;
    const auto dtype = fp16 ? at::kHalf : at::kBFloat16;
    const auto gateType = fp16 ? at::kFloat : at::kBFloat16;
    auto valueShape = q.sizes().vec();
    valueShape[headAxis] = hv;
    CheckTensor(q, "q", q, q.sizes(), dtype);
    CheckTensor(k, "k", q, q.sizes(), dtype);
    CheckTensor(g, "g", q, valueShape, gateType, !fp16);
    CheckTensor(v, "v", q, valueShape, dtype);
    valueShape.pop_back();
    CheckTensor(beta, "beta", q, valueShape, gateType, !fp16);

    Shape shape{batch, tokens, hk, hv, batch, (tokens + chunkSize - 1) / chunkSize, packed, sequenceMajor};
    if (cu.empty()) {
        TORCH_CHECK(indices.empty(), "chunk_kda_fwd_direct: chunk_indices requires cu_seqlens");
    } else {
        TORCH_CHECK(batch == 1 && cu.size() >= 2 && cu.front() == 0 && cu.back() == tokens,
                    "chunk_kda_fwd_direct: cu_seqlens requires B=1 and boundaries from 0 to T=", tokens);
        shape.sequences = cu.size() - 1;
        shape.chunks = 0;
        shape.metadata.assign(cu.begin(), cu.end());
        for (int64_t i = 0; i < shape.sequences; ++i) {
            TORCH_CHECK(cu[i + 1] >= cu[i] && cu[i + 1] <= tokens,
                        "chunk_kda_fwd_direct: invalid cu_seqlens at sequence ", i);
            const int64_t count = (cu[i + 1] - cu[i] + CHUNK - 1) / CHUNK;
            shape.counts.push_back(count);
            shape.chunks += count;
            for (int64_t j = 0; j < count; ++j) {
                shape.metadata.insert(shape.metadata.end(), {i, j});
            }
        }
        TORCH_CHECK(indices.empty() || indices == at::IntArrayRef(shape.metadata).slice(cu.size()),
                    "chunk_kda_fwd_direct: chunk_indices must be the complete sequence-major (sequence, chunk) list");
    }
    TORCH_CHECK(shape.sequences <= UINT32_MAX / hv && shape.chunks <= UINT32_MAX / (batch * hv),
                "chunk_kda_fwd_direct: sequence or chunk count exceeds 32-bit kernel indexing");
    return shape;
}

size_t BuildSchedule(Shape &shape, LaunchPlan &plan, uint32_t cores, size_t sys)
{
    using namespace optiling;
    const bool arch22 = plan.arch22;
    const bool varlen = !shape.counts.empty();
    auto &p = plan.prepare.tiling;
    p.qkHeadNum = shape.hk;
    p.inputSequenceMajor = shape.sequenceMajor;
    ChunkKdaFwdPrepareScheduleContext pc{};
    ChunkKdaFwdFinalizeScheduleContext fc{};
    pc.batch = fc.batch = shape.batch;
    pc.valueHeadNum = fc.valueHeadNum = shape.hv;
    pc.chunksPerSequence = fc.chunksPerSequence = shape.chunks;
    pc.totalVarLenChunks = fc.totalVarLenChunks = shape.chunks;
    pc.aicCoreNum = fc.aicCoreNum = cores;
    pc.libApiWorkspaceBytes = fc.libApiWorkspaceBytes = sys;
    pc.isVarLen = fc.isVarLen = varlen;
    pc.qkHeadNum = shape.hk;
    pc.isArch22 = arch22;
    fc.headGroupSize = arch22 ? 1 : 0;
    ChunkKdaFwdPrepareSchedule ps{};
    TORCH_CHECK(ChunkKdaFwdPrepareTilingProcessor(pc).Process(ps), "chunk_kda_fwd_direct: invalid Prepare schedule");
    p.usedCoreNum = ps.usedCoreNum;
    p.headsPerPartition = ps.headsPerPartition;

    ChunkFwdHTilingContext hc{};
    SetFwdHInputs(hc, shape, plan, cores);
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
    ChunkFwdHTilingProcessor(hc).Process(ht, plan.fwdHBlocks, hBytes);
    auto &fwdH = plan.fwdH.tiling;
    fwdH.batch = ht.batch;
    fwdH.seqlen = ht.seqlen;
    fwdH.kNumHead = ht.kNumHead;
    fwdH.vNumHead = ht.vNumHead;
    fwdH.kHeadDim = ht.kHeadDim;
    fwdH.vHeadDim = ht.vHeadDim;
    fwdH.chunkSize = ht.chunkSize;
    fwdH.shapeBatch = ht.shapeBatch;
    fwdH.tokenBatch = ht.tokenBatch;
    fwdH.vWorkspaceOffset = ht.vWorkspaceOffset;
    fwdH.vUpdateWorkspaceOffset = ht.vUpdateWorkspaceOffset;
    fwdH.kDecayWorkspaceOffset = ht.kDecayWorkspaceOffset;
    fwdH.hWorkspaceOffset = ht.hWorkspaceOffset;
    fwdH.isVariedLen = varlen;
    fwdH.coreBoundCount = ht.coreBoundCount;
    shape.metadata.insert(shape.metadata.end(), ht.coreTaskBounds, ht.coreTaskBounds + ht.coreBoundCount);
    plan.denseT16 = arch22 && !varlen && shape.batch * shape.hv <= 2 * plan.fwdHBlocks;

    ChunkKdaFwdFinalizeSchedule fs{};
    TORCH_CHECK(ChunkKdaFwdFinalizeTilingProcessor(fc).Process(fs), "chunk_kda_fwd_direct: invalid Finalize schedule");
    auto &f = plan.finalize.tiling;
    f.usedCoreNum = fs.usedCoreNum;
    f.headsPerPartition = fs.headsPerPartition;
    // Match the Finalize tiler's minimum work per core for the A5 input mover.
    plan.useInputMover = !arch22 && fs.headsPerPartition == f.valueHeadNum &&
                         fs.chunkWorkItems / fs.usedCoreNum >= (varlen ? 8 : 4);
    return std::max<size_t>({ps.workspaceBytes, hBytes, fs.workspaceBytes});
}

at::Tensor CopyMetadata(const Shape &shape, const at::Device &device)
{
    if (shape.metadata.empty()) {
        return {};
    }
    // One transfer for cu_seqlens, canonical chunk indices and optional per-core bounds.
    auto host = at::empty({static_cast<int64_t>(shape.metadata.size())},
                          at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    std::copy(shape.metadata.begin(), shape.metadata.end(), host.data_ptr<int64_t>());
    return host.to(device, true);
}

Result ChunkKdaFwdDirect(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                         const at::Tensor &beta, double scale, int64_t chunkSize, c10::string_view layout,
                         const OptionalTensor &initial, bool storeFinal, at::OptionalIntArrayRef cu,
                         at::OptionalIntArrayRef indices, bool safeGate, c10::optional<double> lowerBound,
                         bool useGate, const OptionalTensor &aLog, const OptionalTensor &dtBias, bool save,
                         bool returnStates, bool stateVFirst, c10::optional<double> epsilonArg, bool normalize,
                         bool sigmoid, bool allowNeg, c10::optional<bool> exp2Arg, const OptionalTensor &qHatOut,
                         const OptionalTensor &kHatOut, const OptionalTensor &qRstdOut, const OptionalTensor &kRstdOut,
                         const OptionalTensor &betaEffOut)
{
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "chunk_kda_fwd_direct: scale must be finite, got ", scale);
    Shape shape = CheckInputs(q, k, v, g, beta, layout, cu.value_or(at::IntArrayRef{}),
                              indices.value_or(at::IntArrayRef{}), chunkSize);
    const double epsilon = epsilonArg.value_or(DEFAULT_EPSILON);
    const bool useExp2 = exp2Arg.value_or(true);
    TORCH_CHECK(std::isfinite(static_cast<float>(epsilon)) && static_cast<float>(epsilon) > 0,
                "chunk_kda_fwd_direct: epsilon must be positive and finite, got ", epsilon);
    TORCH_CHECK(!allowNeg || sigmoid,
                "chunk_kda_fwd_direct: allow_neg_eigval requires use_beta_sigmoid_in_kernel");
    const bool switches = normalize || sigmoid || !useExp2 || epsilon != DEFAULT_EPSILON;
    const auto minChunks = shape.counts.empty() ? shape.chunks
                                                : *std::min_element(shape.counts.begin(), shape.counts.end());
    const bool single = minChunks == 0 || (!switches && shape.hv * shape.chunks < THREE_STAGE_MIN_WORK);
    TORCH_CHECK(q.scalar_type() != at::kHalf || (single && layout == "BNSD" && shape.counts.empty()),
                "chunk_kda_fwd_direct: FP16 q/k/v require dense BNSD on the single-operator path");
    const bool exportAux = qHatOut || kHatOut || qRstdOut || kRstdOut || betaEffOut;
    TORCH_CHECK(!single || !exportAux, "chunk_kda_fwd_direct: optional saved outputs require the three-stage path");
    TORCH_CHECK(minChunks > 0 || !switches, "chunk_kda_fwd_direct: three-stage switches require nonempty sequences");
    const float lower = lowerBound.value_or(-5.0);
    TORCH_CHECK(useGate == aLog.has_value() && (useGate || !dtBias),
                "chunk_kda_fwd_direct: use_gate_in_kernel requires A_log, and must be enabled with A_log or dt_bias");
    TORCH_CHECK(single || useGate || !safeGate,
                "chunk_kda_fwd_direct: the three-stage path requires use_gate_in_kernel with safe_gate");
    TORCH_CHECK(!useGate || !safeGate || (lower >= -5.0F && lower < 0.0F),
                "chunk_kda_fwd_direct: safe_gate requires lower_bound in [-5, 0), got ", lower);
    if (aLog) {
        CheckTensor(*aLog, "A_log", q, {shape.hv}, at::kFloat);
    }
    if (dtBias) {
        CheckTensor(*dtBias, "dt_bias", q, {shape.hv * DIM}, at::kFloat);
    }
    const std::vector<int64_t> stateShape{shape.sequences, shape.hv, DIM, DIM};
    if (initial) {
        CheckTensor(*initial, "initial_state", q, stateShape, at::kFloat);
    }
    const c10::OptionalDeviceGuard guard(q.device());
    // Check and bind each optional output once, in head-major layout.
    std::vector<at::Tensor> live;
    if (exportAux) {
        live = {q, k, v, g, beta};
        for (const auto *input : {&initial, &aLog, &dtBias}) {
            if (*input) {
                live.push_back(**input);
            }
        }
    }
    const bool aux = !single && (save || exportAux);
    const auto saved = [&](const OptionalTensor &slot, const char *name, std::initializer_list<int64_t> dims,
                           at::ScalarType dtype) {
        if (!slot) {
            return aux && !q.is_meta() ? at::empty(OutputShape(shape, dims), q.options().dtype(dtype)) : at::Tensor{};
        }
        CheckTensor(*slot, name, q, OutputShape(shape, dims), dtype);
        TORCH_CHECK(slot->is_contiguous(), "chunk_kda_fwd_direct: ", name, " must be contiguous");
        for (const auto &t : live) {
            at::assert_no_overlap(*slot, t);
        }
        live.push_back(*slot);
        return *slot;
    };
    auto qHat = saved(qHatOut, "q_hat_out", {shape.hk, shape.tokens, DIM}, at::kBFloat16);
    auto kHat = saved(kHatOut, "k_hat_out", {shape.hk, shape.tokens, DIM}, at::kBFloat16);
    auto qRstd = saved(qRstdOut, "q_rstd_out", {shape.hk, shape.tokens}, at::kFloat);
    auto kRstd = saved(kRstdOut, "k_rstd_out", {shape.hk, shape.tokens}, at::kFloat);
    auto betaEff = saved(betaEffOut, "beta_eff_out", {shape.hv, shape.tokens}, at::kFloat);

    auto outputs = MakeOutputs(shape, q.options(), storeFinal, single || aux);
    auto &[out, final, gk, aqk, akk, w, u, qg, kg, vNew, h] = outputs;
    if (!q.is_meta()) {
        auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        TORCH_CHECK(platform != nullptr, "chunk_kda_fwd_direct: cannot query NPU platform");
        const auto cores = platform->GetCoreNumAic();
        const auto sys = platform->GetLibApiWorkSpaceSize();
        const bool qIsBf16 = q.scalar_type() == at::kBFloat16;
        const bool varlen = !shape.counts.empty();
        LaunchPlan plan{};
        auto &p = plan.prepare;
        auto &fwdH = plan.fwdH;
        auto &f = plan.finalize;
        plan.arch22 = platform->GetCurNpuArch() == NpuArch::DAV_2201;
        plan.gateFp32 = g.scalar_type() == at::kFloat;
        plan.betaFp32 = beta.scalar_type() == at::kFloat;
        p.tiling.scale = scale;
        p.tiling.lowerBound = plan.direct.lowerBound = lower;
        p.tiling.hasDtBias = plan.direct.hasDtBias = dtBias.has_value();
        fwdH.tiling.useInitialState = initial.has_value();
        fwdH.tiling.storeFinalState = storeFinal;
        p.tiling.batch = f.tiling.batch = shape.batch;
        plan.direct.seqNum = p.tiling.seqNum = f.tiling.seqNum = shape.sequences;
        p.tiling.seqLen = f.tiling.seqLen = shape.tokens;
        p.tiling.valueHeadNum = f.tiling.valueHeadNum = shape.hv;
        p.tiling.totalChunks = f.tiling.totalChunks = shape.chunks;
        plan.direct.isVarLen = p.tiling.isVarLen = f.tiling.isVarLen = varlen;
        f.tiling.outputSequenceMajor = true;
        f.tiling.stateVFirst = !single && stateVFirst;

        size_t bytes;
        if (single) {
            auto &tiling = plan.direct;
            tiling.storeVNew = save;
            tiling.storeH = save || returnStates;
            tiling.inputSequenceMajor = shape.sequenceMajor && !shape.packed;
            tiling.inputRank = 4;
            tiling.gateDataType = plan.gateFp32 ? 2 : 1;
            tiling.safeGate = safeGate;
            tiling.useGateInKernel = tiling.hasALog = useGate;
            bytes = BuildDirectSchedule(shape, plan, cores, sys, qIsBf16);
        } else {
            p.tiling.epsilon = epsilon;
            p.tiling.useExp2 = useExp2;
            p.tiling.normMode = normalize ? CHUNK_KDA_FWD_PREPARE_NORM_L2 : CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY;
            p.tiling.betaMode = !sigmoid ? CHUNK_KDA_FWD_PREPARE_BETA_RAW :
                                allowNeg ? CHUNK_KDA_FWD_PREPARE_BETA_TWO_SIGMOID : CHUNK_KDA_FWD_PREPARE_BETA_SIGMOID;
            p.tiling.gateMode = !useGate ? CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP :
                                safeGate ? CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID : CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS;
            p.tiling.outputMode = aux ? CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE : CHUNK_KDA_FWD_PREPARE_OUTPUT_FORWARD;
            // Without states, a one-chunk sequence skips both FwdH cube stages.
            // On A2 mixing these with longer chains can corrupt h and vNew.
            // Finalize overwrites the temporary state in out on the same stream.
            if (plan.arch22 && !initial && !storeFinal && minChunks == 1 && shape.chunks > shape.sequences) {
                fwdH.tiling.storeFinalState = true;
                const size_t stateBytes = shape.sequences * shape.hv * DIM * DIM * sizeof(float);
                final = out.nbytes() >= stateBytes ? out : at::empty(stateShape, q.options().dtype(at::kFloat));
            }
            bytes = BuildSchedule(shape, plan, cores, sys);
        }
        auto workspace = at::empty({static_cast<int64_t>(bytes)}, q.options().dtype(at::kByte));
        auto metadata = CopyMetadata(shape, q.device());
        if (varlen) {
            p.cuSeqlens = fwdH.cuSeqlens = f.cuSeqlens = Ptr(metadata);
            p.chunkIndices = fwdH.chunkIndices = f.chunkIndices =
                Ptr(metadata) + (shape.sequences + 1) * sizeof(int64_t);
        }
        if (fwdH.tiling.coreBoundCount) {
            fwdH.tiling.coreBoundsGm = metadata.data_ptr<int64_t>() +
                                       (varlen ? shape.sequences + 1 + shape.chunks * 2 : 0);
        }

        // The original kernels require packed inputs and beta in head-major order.
        const auto input = [&](const at::Tensor &x) {
            return (single && shape.packed && shape.sequenceMajor ? x.transpose(0, 1) : x).contiguous();
        };
        const auto qIn = input(q), kIn = input(k), vIn = input(v), gIn = input(g);
        const auto betaIn = (single && shape.sequenceMajor ? beta.transpose(-2, -1) : beta).contiguous();
        const auto logIn = aLog ? aLog->contiguous() : at::Tensor{};
        const auto biasIn = dtBias ? dtBias->contiguous() : at::Tensor{};
        auto state = initial ? (single && stateVFirst ? initial->transpose(-1, -2) : *initial).contiguous()
                             : at::Tensor{};
        auto qgScaled = single ? at::Tensor{} : at::empty_like(w);
        p.q = Ptr(qIn);
        p.k = Ptr(kIn);
        p.v = Ptr(vIn);
        p.rawGate = Ptr(gIn);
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
        fwdH.k = p.kg;
        fwdH.w = p.w;
        fwdH.u = p.u;
        fwdH.gk = p.gk;
        fwdH.initialState = Ptr(state);
        fwdH.h = Ptr(h);
        fwdH.vNew = Ptr(vNew);
        fwdH.finalState = Ptr(final);
        fwdH.workspace = p.workspace;
        f.qgScaled = p.qgScaled;
        f.aqk = p.aqk;
        f.vNew = fwdH.vNew;
        f.h = fwdH.h;
        f.attnOut = Ptr(out);

        // Keep storage alive while torch_npu queues the launches on the caller's stream.
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        std::vector<at::Tensor> buffers{qIn, kIn, vIn, gIn, betaIn, state, logIn, biasIn,
                                        workspace, metadata, qgScaled, qHat, kHat, qRstd,
                                        kRstd, betaEff, gk, aqk, akk, w, u, qg, kg, vNew, h, final, out};
        auto launch = [plan, stream, single, qIsBf16, buffers = std::move(buffers)]() -> int {
            (void)buffers;
            if (!single) {
                LaunchThreeStages(plan, stream);
            } else if (!qIsBf16) {
                LaunchStages<half>(plan, stream);
            } else if (plan.betaFp32) {
                LaunchStages<bfloat16_t>(plan, stream);
            } else {
                LaunchStages<bfloat16_t, bfloat16_t>(plan, stream);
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

} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_fwd_direct(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, int chunk_size=64, "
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
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirect);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
