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
    // The original BNSD entry supplies gk directly. Raw gates and sequence
    // metadata are present only when the public interface requests them.
    GM_ADDR rawGate;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR cuSeqlens;
    GM_ADDR chunkIndices;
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
    int64_t prepareQgScaledOffset;
    int64_t prepareWSeedOffset;
    int64_t prepareUSeedOffset;
    int64_t prepareAqkFp32Offset;
    int64_t prepareAkkFp32Offset;
    int64_t prepareScratchOffset;
    int64_t postWuUsedCoreNum;
    int64_t postWuQgScaledOffset;
    int64_t postWuWSeedOffset;
    int64_t postWuUSeedOffset;
    int64_t postWuScratchOffset;
    int64_t fwdHBatch;
    int64_t fwdHSeqlen;
    int64_t fwdHKNumHead;
    int64_t fwdHVNumHead;
    int64_t fwdHKHeadDim;
    int64_t fwdHVHeadDim;
    int64_t fwdHChunkSize;
    bool fwdHUseInitialState;
    bool fwdHStoreFinalState;
    int64_t fwdHIsVariedLen;
    int64_t fwdHShapeBatch;
    int64_t fwdHTokenBatch;
    int64_t fwdHVWorkspaceOffset;
    int64_t fwdHVUpdateWorkspaceOffset;
    int64_t fwdHKDecayWorkspaceOffset;
    int64_t fwdHHWorkspaceOffset;
    int64_t fwdHNumSeqWorkspaceOffset;
    int64_t fwdHNumChunksWorkspaceOffset;
    int64_t fwdHWorkspaceBaseOffset;
    int64_t outputUsedCoreNum;
    int64_t outputQgScaledOffset;
    int64_t outputScratchOffset;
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

uint64_t AlignUp(uint64_t value)
{
    return (value + WORKSPACE_ALIGN - 1) / WORKSPACE_ALIGN * WORKSPACE_ALIGN;
}

struct LaunchPlan {
    KdaPrepare::PrepareKernelArgs prepare{};
    GDN::FwdHKernelArgs recurrent{};
    KdaFinalize::FinalizeArgs finalize{};
    uint32_t recurrentBlocks = 0;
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
void LaunchGate(const PrepareKernelArgs &args, aclrtStream stream)
{
#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
    PrepareKernel<G, B, Norm, Gate><<<args.tiling.usedCoreNum, nullptr, stream>>>(args);
#else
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
void LaunchNorm(const PrepareKernelArgs &args, aclrtStream stream)
{
    switch (args.tiling.gateMode) {
        case CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS:
            return LaunchGate<G, B, Norm, CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS>(args, stream);
        case CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID:
            return LaunchGate<G, B, Norm, CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID>(args, stream);
        default:
            return LaunchGate<G, B, Norm, CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP>(args, stream);
    }
}

template <typename G, typename B>
void LaunchTypedPrepare(const PrepareKernelArgs &args, aclrtStream stream)
{
    if (args.tiling.normMode == CHUNK_KDA_FWD_PREPARE_NORM_L2) {
        return LaunchNorm<G, B, CHUNK_KDA_FWD_PREPARE_NORM_L2>(args, stream);
    }
    LaunchNorm<G, B, CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY>(args, stream);
}

template <bool StoreFinal, bool DenseT16, bool StateVFirst, bool Exp2>
__global__ __aicore__ void KdaRecurrentKernel(GDN::FwdHKernelArgs args)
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
    if (plan.denseT16) {
        return LaunchStateLayout<StoreFinal, true, Exp2>(plan, stream);
    }
    LaunchStateLayout<StoreFinal, false, Exp2>(plan, stream);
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
    if (plan.useInputMover) {
        KdaFinalizeMoverKernel<<<blocks, nullptr, stream>>>(plan.finalize);
        return;
    }
    KdaFinalizeKernel<<<blocks, nullptr, stream>>>(plan.finalize);
}

void LaunchThreeStages(const LaunchPlan &plan, aclrtStream stream)
{
    const auto &p = plan.prepare;
    if (plan.gateFp32) {
        plan.betaFp32 ? LaunchTypedPrepare<float, float>(p, stream)
                      : LaunchTypedPrepare<float, bfloat16_t>(p, stream);
    } else {
        plan.betaFp32 ? LaunchTypedPrepare<bfloat16_t, float>(p, stream)
                      : LaunchTypedPrepare<bfloat16_t, bfloat16_t>(p, stream);
    }
    LaunchRecurrent(plan, stream);
    LaunchFinalize(plan, stream);
}

template <bool SAFE_GATE, typename T, typename BetaT = float>
__global__ __aicore__ void ChunkKdaPrepareDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR aqk, GM_ADDR akk, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR w, GM_ADDR u, GM_ADDR vNew, GM_ADDR h, GM_ADDR attnOut, GM_ADDR finalState,
    GM_ADDR workspace, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    AscendC::TPipe pipe;
    if (tiling.rawGate) {
        KdaForward::ChunkKdaFwdAddresses addr{};
        addr.gk = gk;
        addr.w = w;
        addr.u = u;
        addr.kg = kg;
        addr.qg = qg;
        addr.vNew = vNew;
        addr.qgScaled = userWorkspace + tiling.prepareQgScaledOffset;
        addr.uSeed = userWorkspace + tiling.prepareUSeedOffset;
        KdaForward::RunFrontEnd<SAFE_GATE, T, float, BetaT, DirectKdaTilingData, 64, 128, 128>(
            q, k, v, tiling.rawGate, beta, tiling.aLog, tiling.dtBias, initialState,
            tiling.cuSeqlens, tiling.chunkIndices, aqk, akk, addr, userWorkspace, tiling, pipe);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            if (tiling.useDenseFwdH) {
                KdaForward::arch35::ChunkKdaFwdFwdH<T, float, DirectKdaTilingData> fwdH;
                fwdH.Init(gk, initialState, attnOut, finalState, aqk, akk, w, u, addr.qgScaled, kg, vNew, h, tiling);
                fwdH.Process();
            }
        }
#endif
        return;
    }
    // Match the existing tiling keys in chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.cpp.
    if (tiling.chunkSize == 64 && tiling.kHeadDim == 128 && tiling.vHeadDim == 128) {
        KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, float, float, DirectKdaTilingData, 64, 128, 128>(
            q, k, v, gk, nullptr, nullptr, nullptr, beta, nullptr, nullptr, nullptr, aqk, akk, qg,
            userWorkspace + tiling.prepareQgScaledOffset, userWorkspace + tiling.prepareWSeedOffset,
            userWorkspace + tiling.prepareUSeedOffset, kg, userWorkspace, tiling, pipe);
        return;
    }
    KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, float, float, DirectKdaTilingData, 0, 0, 0>(
        q, k, v, gk, nullptr, nullptr, nullptr, beta, nullptr, nullptr, nullptr, aqk, akk, qg,
        userWorkspace + tiling.prepareQgScaledOffset,
        userWorkspace + tiling.prepareWSeedOffset,
        userWorkspace + tiling.prepareUSeedOffset,
        kg, userWorkspace, tiling, pipe);
}

template <typename T>
__global__ __aicore__ void ChunkKdaPostWuDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR kg, GM_ADDR vNew,
    GM_ADDR workspace, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    AscendC::TPipe pipe;
    KdaPostWu::RunChunkKdaPostWu<T, float, float>(
        q, k, v, gk, beta, initialState, nullptr, nullptr,
        userWorkspace + tiling.postWuWSeedOffset, akk,
        userWorkspace + tiling.postWuUSeedOffset,
        w, u, kg, vNew, userWorkspace, tiling, pipe);
}

template <typename T, typename TileShapes>
__aicore__ inline void RunChunkKdaFwdHDirect(
    GM_ADDR kg, GM_ADDR w, GM_ADDR u, GM_ADDR gk, GM_ADDR initialState,
    GM_ADDR h, GM_ADDR vNew, GM_ADDR finalState, GM_ADDR userWorkspace,
    const DirectKdaTilingData &tiling)
{
    ChunkGatedDeltaRuleFwdHTilingData stateTiling{};
    stateTiling.batch = tiling.fwdHBatch;
    stateTiling.seqlen = tiling.fwdHSeqlen;
    stateTiling.kNumHead = tiling.fwdHKNumHead;
    stateTiling.vNumHead = tiling.fwdHVNumHead;
    stateTiling.kHeadDim = tiling.fwdHKHeadDim;
    stateTiling.vHeadDim = tiling.fwdHVHeadDim;
    stateTiling.chunkSize = tiling.fwdHChunkSize;
    stateTiling.useInitialState = tiling.fwdHUseInitialState;
    stateTiling.storeFinalState = tiling.fwdHStoreFinalState;
    stateTiling.isVariedLen = tiling.fwdHIsVariedLen;
    stateTiling.shapeBatch = tiling.fwdHShapeBatch;
    stateTiling.tokenBatch = tiling.fwdHTokenBatch;
    stateTiling.vWorkspaceOffset = tiling.fwdHVWorkspaceOffset;
    stateTiling.vUpdateWorkspaceOffset = tiling.fwdHVUpdateWorkspaceOffset;
    stateTiling.kDecayWorkspaceOffset = tiling.fwdHKDecayWorkspaceOffset;
    stateTiling.hWorkspaceOffset = tiling.fwdHHWorkspaceOffset;
    stateTiling.numSeqWorkspaceOffset = tiling.fwdHNumSeqWorkspaceOffset;
    stateTiling.numChunksWorkspaceOffset = tiling.fwdHNumChunksWorkspaceOffset;
    stateTiling.useG = false;
    stateTiling.useGk = true;

    using FwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernel<
        T, float, float, float, TileShapes, true, false, true>;
    FwdHKernel stateOp;
    stateOp.InitFromData(kg, w, u, gk, gk, initialState, tiling.cuSeqlens, tiling.chunkIndices,
                         h, vNew, finalState, stateTiling,
                         userWorkspace + tiling.fwdHWorkspaceBaseOffset);
    stateOp.Process();
}

template <typename T>
__global__ __aicore__ void ChunkKdaFwdHDirectKernel(
    GM_ADDR kg, GM_ADDR w, GM_ADDR u, GM_ADDR gk, GM_ADDR initialState,
    GM_ADDR h, GM_ADDR vNew, GM_ADDR finalState, GM_ADDR workspace,
    DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    if (tiling.vHeadDim > 128) {
        RunChunkKdaFwdHDirect<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes256>(
            kg, w, u, gk, initialState, h, vNew, finalState, userWorkspace, tiling);
    } else {
        RunChunkKdaFwdHDirect<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(
            kg, w, u, gk, initialState, h, vNew, finalState, userWorkspace, tiling);
    }
}

template <typename T, typename BetaT>
__global__ __aicore__ void ChunkKdaOutputDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h, GM_ADDR attnOut, GM_ADDR workspace,
    DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        if (tiling.chunkSize == 64 && tiling.vHeadDim == 128 &&
            (tiling.rawGate != nullptr || tiling.seqlen % tiling.chunkSize == 0)) {
            KdaFinalize::FinalizeArgs args{};
            args.qgScaled = userWorkspace + tiling.outputQgScaledOffset;
            args.aqk = aqk;
            args.vNew = vNew;
            args.h = h;
            args.attnOut = attnOut;
            args.cuSeqlens = tiling.cuSeqlens;
            args.chunkIndices = tiling.chunkIndices;
            args.tiling.batch = tiling.batch;
            args.tiling.seqNum = tiling.seqNum;
            args.tiling.seqLen = tiling.seqlen;
            args.tiling.valueHeadNum = args.tiling.headsPerPartition = tiling.vHeadNum;
            args.tiling.totalChunks = tiling.totalChunks;
            args.tiling.usedCoreNum = tiling.outputUsedCoreNum;
            args.tiling.isVarLen = tiling.isVarLen;
            args.tiling.outputSequenceMajor = true;
            KdaFinalize::RunFinalize<false, false, true>(args);
            return;
        }
    }
#endif
    AscendC::TPipe pipe;
    KdaFinalize::RunChunkKdaOutput<T, float, BetaT>(
        q, k, v, gk, beta, initialState, tiling.cuSeqlens, tiling.chunkIndices,
        userWorkspace + tiling.outputQgScaledOffset, aqk, vNew, h, attnOut,
        userWorkspace, tiling, pipe);
}

template <bool SAFE_GATE, typename T, typename BetaT = float>
void LaunchStages(
    uint32_t blockDim, aclrtStream stream, const DirectKdaTilingData &tiling,
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, const c10::optional<at::Tensor> &initialState,
    const DirectOutputs &outputs, const at::Tensor &workspace)
{
    auto ptr = [](const at::Tensor &tensor) -> GM_ADDR {
        return tensor.defined() ? (GM_ADDR)tensor.data_ptr() : nullptr;
    };
    GM_ADDR initialPtr = initialState.has_value() ?
        (GM_ADDR)initialState.value().data_ptr() : nullptr;
    ChunkKdaPrepareDirectKernel<SAFE_GATE, T, BetaT><<<blockDim, nullptr, stream>>>(
        ptr(q), ptr(k), ptr(v), ptr(gk), ptr(beta), tiling.hasInitialState ? initialPtr : nullptr,
        ptr(outputs.aqk), ptr(outputs.akk), ptr(outputs.qg), ptr(outputs.kg),
        ptr(outputs.w), ptr(outputs.u), ptr(outputs.vNew), ptr(outputs.h), ptr(outputs.attnOut),
        ptr(outputs.finalState), ptr(workspace), tiling);
    if (tiling.useDenseFwdH) {
        return;
    }
    if (!tiling.rawGate) {
        ChunkKdaPostWuDirectKernel<T><<<blockDim, nullptr, stream>>>(
            ptr(q), ptr(k), ptr(v), ptr(gk), ptr(beta), initialPtr,
            ptr(outputs.akk), ptr(outputs.w), ptr(outputs.u), ptr(outputs.kg),
            ptr(outputs.vNew), ptr(workspace), tiling);
    }
    ChunkKdaFwdHDirectKernel<T><<<blockDim, nullptr, stream>>>(
        ptr(outputs.kg), ptr(outputs.w), ptr(outputs.u), ptr(gk), initialPtr,
        ptr(outputs.h), ptr(outputs.vNew), ptr(outputs.finalState),
        ptr(workspace), tiling);
    ChunkKdaOutputDirectKernel<T, BetaT><<<blockDim, nullptr, stream>>>(
        ptr(q), ptr(k), ptr(v), ptr(gk), ptr(beta), initialPtr,
        ptr(outputs.aqk), ptr(outputs.vNew), ptr(outputs.h), ptr(outputs.attnOut),
        ptr(workspace), tiling);
}

DirectOutputs MakeOutputs(
    const at::Tensor &q, const at::Tensor &v, int64_t chunkSize, bool outputFinalState,
    int64_t sequences = 0, int64_t chunks = 0, bool needQg = true)
{
    int64_t batch = q.size(0);
    int64_t hv = v.size(1);
    int64_t seqlen = q.size(2);
    int64_t kdim = q.size(3);
    int64_t vdim = v.size(3);
    int64_t totalChunks = chunks ? chunks : (seqlen + chunkSize - 1) / chunkSize;
    auto fp32 = q.options().dtype(at::kFloat);
    return {
        at::empty({batch, seqlen, hv, vdim}, q.options()),
        outputFinalState ? at::empty({sequences ? sequences : batch, hv, kdim, vdim}, fp32) : at::Tensor{},
        at::empty({batch, hv, seqlen, chunkSize}, q.options()),
        at::empty({batch, hv, seqlen, chunkSize}, q.options()),
        at::empty({batch, hv, seqlen, kdim}, q.options()),
        at::empty({batch, hv, seqlen, vdim}, q.options()),
        needQg ? at::empty({batch, hv, seqlen, kdim}, q.options()) : at::Tensor{},
        at::empty({batch, hv, seqlen, kdim}, q.options()),
        at::empty({batch, hv, seqlen, vdim}, q.options()),
        at::empty({batch, totalChunks, hv, kdim, vdim}, q.options()),
    };
}

void CheckInputs(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, const c10::optional<at::Tensor> &initialState, int64_t chunkSize)
{
    TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1,
                "chunk_kda_fwd_direct: inputs must be NPU tensors");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                    gk.is_contiguous() && beta.is_contiguous(),
                "chunk_kda_fwd_direct: BNSD inputs must be contiguous");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && gk.dim() == 4 && beta.dim() == 3,
                "chunk_kda_fwd_direct: only dense BNSD rank-4 inputs are supported by this route");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
                "chunk_kda_fwd_direct: q/k/v must be float16 or bfloat16");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
                "chunk_kda_fwd_direct: q/k/v dtype must match");
    TORCH_CHECK(gk.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
                "chunk_kda_fwd_direct: the direct route currently requires FP32 gk/beta");
    TORCH_CHECK(q.sizes() == k.sizes(), "chunk_kda_fwd_direct: q and k shapes must match");
    TORCH_CHECK(chunkSize == 64 || chunkSize == 128,
                "chunk_kda_fwd_direct: chunk_size must be 64 or 128");
    TORCH_CHECK(q.size(3) == 128 && (v.size(3) == 128 || v.size(3) == 256),
                "chunk_kda_fwd_direct: K must be 128 and V must be 128 or 256");
    TORCH_CHECK(v.size(0) == q.size(0) && v.size(2) == q.size(2) &&
                    gk.size(0) == q.size(0) && gk.size(1) == v.size(1) &&
                    gk.size(2) == q.size(2) && gk.size(3) == q.size(3) &&
                    beta.size(0) == q.size(0) && beta.size(1) == v.size(1) &&
                    beta.size(2) == q.size(2),
                "chunk_kda_fwd_direct: v/gk/beta shape mismatch");
    TORCH_CHECK(v.size(1) >= q.size(1) && v.size(1) % q.size(1) == 0,
                "chunk_kda_fwd_direct: H_v must be divisible by H_k");
    if (initialState.has_value()) {
        TORCH_CHECK(initialState.value().scalar_type() == at::kFloat && initialState.value().is_contiguous(),
                    "chunk_kda_fwd_direct: initial_state must be contiguous FP32");
        TORCH_CHECK(initialState.value().sizes() ==
                        at::IntArrayRef({q.size(0), v.size(1), q.size(3), v.size(3)}),
                    "chunk_kda_fwd_direct: initial_state shape mismatch");
    }
}

using DirectReturn = std::tuple<
    at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>>;

DirectReturn
ChunkKdaFwdDirectMeta(
    const at::Tensor &q, const at::Tensor &, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &, double, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate)
{
    (void)safeGate;
    auto outputs = MakeOutputs(q, v, chunkSize, outputFinalState);
    c10::optional<at::Tensor> finalState = outputFinalState ?
        c10::optional<at::Tensor>(outputs.finalState) : c10::nullopt;
    return {outputs.attnOut, finalState, gk, outputs.aqk, outputs.akk, outputs.w,
            outputs.u, outputs.qg, outputs.kg, outputs.vNew, outputs.h, initialState};
}


void RunDirectStages(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, double scale, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate,
    const DirectOutputs &outputs, DirectKdaTilingData tiling, std::vector<at::Tensor> gateInputs = {})
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "chunk_kda_fwd_direct: PlatformAscendCManager is null");
    uint32_t blockDim = static_cast<uint32_t>(platform->GetCoreNumAic());
    size_t sysWorkspace = static_cast<size_t>(platform->GetLibApiWorkSpaceSize());
    int64_t totalChunks = outputs.h.size(1);
    const uint64_t dataBytes = q.element_size();
    const uint64_t tokenHeadCount =
        static_cast<uint64_t>(q.size(0)) * v.size(1) * q.size(2);
    const uint64_t qgScaledOffset = 0;
    const uint64_t qgScaledBytes = tokenHeadCount * q.size(3) * dataBytes;
    const uint64_t phaseBaseOffset = AlignUp(qgScaledBytes);
    const uint64_t wSeedOffset = phaseBaseOffset;
    const uint64_t uSeedOffset = AlignUp(wSeedOffset + qgScaledBytes);
    const uint64_t uSeedBytes = tokenHeadCount * v.size(3) * dataBytes;
    const uint64_t aqkFp32Offset = AlignUp(uSeedOffset + uSeedBytes);
    const uint64_t matrixFp32Bytes = tokenHeadCount * chunkSize * sizeof(float);
    const uint64_t akkFp32Offset = AlignUp(aqkFp32Offset + matrixFp32Bytes);
    const uint64_t prepareScratchOffset = AlignUp(akkFp32Offset + matrixFp32Bytes);
    const uint64_t solvePipelineDepth = safeGate ? SOLVE_PIPELINE_DEPTH : 1;
    const uint64_t solveScratch = static_cast<uint64_t>(blockDim) * solvePipelineDepth *
                                  SOLVE_SCRATCH_SLOTS * chunkSize * chunkSize * sizeof(float);
    const uint64_t scoreScratch = static_cast<uint64_t>(blockDim) * SCORE_QUEUE_SLOTS *
                                  SCORE_SCRATCH_PLANES * chunkSize * q.size(3) * dataBytes;
    const uint64_t prepareEnd = prepareScratchOffset + AlignUp(solveScratch) + scoreScratch;
    const uint64_t postScratchOffset = AlignUp(uSeedOffset + uSeedBytes);
    const uint64_t postScratchBytes = static_cast<uint64_t>(q.size(0)) * v.size(1) *
                                      totalChunks * chunkSize * q.size(3) * sizeof(float);
    const uint64_t postEnd = postScratchOffset + postScratchBytes;

    optiling::ChunkGatedDeltaRuleFwdHTilingContext stateContext{};
    stateContext.seqlen = q.size(2);
    stateContext.kNumHead = v.size(1);
    stateContext.kHeadDim = q.size(3);
    stateContext.vNumHead = v.size(1);
    stateContext.vHeadDim = v.size(3);
    stateContext.shapeBatchDim = q.size(0);
    stateContext.hasCuSeqlens = tiling.isVarLen;
    stateContext.cuSeqlensDim0 = tiling.isVarLen ? tiling.seqNum + 1 : 0;
    stateContext.dataType = q.scalar_type() == at::kBFloat16 ?
        optiling::GDN_FWD_H_DTYPE_BF16 : optiling::GDN_FWD_H_DTYPE_FP16;
    stateContext.gDataType = optiling::GDN_FWD_H_DTYPE_FP32;
    stateContext.useInitialState = initialState.has_value();
    stateContext.stateDataType = optiling::GDN_FWD_H_DTYPE_FP32;
    stateContext.useG = false;
    stateContext.useGk = true;
    stateContext.storeFinalState = outputFinalState;
    stateContext.chunkSize = chunkSize;
    stateContext.aicCoreNum = blockDim;
    stateContext.libApiWorkSpaceSize = 0;
    ChunkGatedDeltaRuleFwdHTilingData stateTilingHost{};
    size_t stateWorkspaceSize = 0;
    uint32_t stateBlockDim = 0;
    optiling::ChunkGatedDeltaRuleFwdHTilingProcessor(stateContext).Process(
        stateTilingHost, stateBlockDim, stateWorkspaceSize);
    TORCH_CHECK(stateBlockDim == blockDim, "chunk_kda_fwd_direct: inconsistent state block dim");

    const uint64_t stateEnd = phaseBaseOffset + stateWorkspaceSize;
    const uint64_t outputScratchOffset = phaseBaseOffset;
    const uint64_t outputElements = tokenHeadCount * v.size(3);
    const uint64_t outputEnd = outputScratchOffset + 2 * outputElements * sizeof(float);
    const uint64_t userWorkspaceBytes = AlignUp(std::max({prepareEnd, postEnd, stateEnd, outputEnd}));
    auto workspace = at::empty({static_cast<int64_t>(sysWorkspace + userWorkspaceBytes)}, q.options().dtype(at::kByte));

    tiling.batch = q.size(0);
    if (!tiling.isVarLen) {
        tiling.seqNum = q.size(0);
    }
    tiling.qHeadNum = q.size(1);
    tiling.vHeadNum = v.size(1);
    tiling.seqlen = q.size(2);
    tiling.kHeadDim = q.size(3);
    tiling.vHeadDim = v.size(3);
    tiling.chunkSize = chunkSize;
    tiling.totalChunks = totalChunks;
    tiling.scale = static_cast<float>(scale);
    tiling.hasInitialState = tiling.rawGate && initialState.has_value();
    tiling.storeFinalState = outputFinalState;
    tiling.safeGate = safeGate;
    tiling.gateUsedCoreNum = 2 * blockDim;
    tiling.storeQG = outputs.qg.defined();
    if (tiling.rawGate) {
        const auto config = optiling::arch35::ConfigureChunkKdaFwdArch35(
            platform->GetCurNpuArch() != NpuArch::DAV_2201, true, tiling.gateDataType == 2,
            tiling.useGateInKernel, tiling.useGateInKernel, safeGate, tiling.isVarLen, tiling.seqlen,
            tiling.vHeadNum, chunkSize, tiling.kHeadDim, tiling.vHeadDim, tiling.storeQG, true, true);
        // The dense kernel can reuse a core across heads. Keep the original separate
        // state and output launches when there are more tasks than cores.
        tiling.useDenseFwdH = config.useDenseFwdH && tiling.batch * tiling.vHeadNum <= blockDim;
        tiling.computeGateInPrepare = config.computeGateInPrepare;
        tiling.fusePostWu = config.fusePostWu;
    }
    tiling.prepareUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.prepareQgScaledOffset = static_cast<int64_t>(qgScaledOffset);
    tiling.prepareWSeedOffset = static_cast<int64_t>(wSeedOffset);
    tiling.prepareUSeedOffset = static_cast<int64_t>(uSeedOffset);
    tiling.prepareAqkFp32Offset = static_cast<int64_t>(aqkFp32Offset);
    tiling.prepareAkkFp32Offset = static_cast<int64_t>(akkFp32Offset);
    tiling.prepareScratchOffset = static_cast<int64_t>(prepareScratchOffset);
    tiling.postWuUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.postWuQgScaledOffset = static_cast<int64_t>(qgScaledOffset);
    tiling.postWuWSeedOffset = static_cast<int64_t>(wSeedOffset);
    tiling.postWuUSeedOffset = static_cast<int64_t>(uSeedOffset);
    tiling.postWuScratchOffset = static_cast<int64_t>(postScratchOffset);
    tiling.fwdHBatch = stateTilingHost.batch;
    tiling.fwdHSeqlen = stateTilingHost.seqlen;
    tiling.fwdHKNumHead = stateTilingHost.kNumHead;
    tiling.fwdHVNumHead = stateTilingHost.vNumHead;
    tiling.fwdHKHeadDim = stateTilingHost.kHeadDim;
    tiling.fwdHVHeadDim = stateTilingHost.vHeadDim;
    tiling.fwdHChunkSize = stateTilingHost.chunkSize;
    tiling.fwdHUseInitialState = stateTilingHost.useInitialState;
    tiling.fwdHStoreFinalState = stateTilingHost.storeFinalState;
    tiling.fwdHIsVariedLen = stateTilingHost.isVariedLen;
    tiling.fwdHShapeBatch = stateTilingHost.shapeBatch;
    tiling.fwdHTokenBatch = stateTilingHost.tokenBatch;
    tiling.fwdHVWorkspaceOffset = stateTilingHost.vWorkspaceOffset;
    tiling.fwdHVUpdateWorkspaceOffset = stateTilingHost.vUpdateWorkspaceOffset;
    tiling.fwdHKDecayWorkspaceOffset = stateTilingHost.kDecayWorkspaceOffset;
    tiling.fwdHHWorkspaceOffset = stateTilingHost.hWorkspaceOffset;
    tiling.fwdHNumSeqWorkspaceOffset = stateTilingHost.numSeqWorkspaceOffset;
    tiling.fwdHNumChunksWorkspaceOffset = stateTilingHost.numChunksWorkspaceOffset;
    tiling.fwdHWorkspaceBaseOffset = static_cast<int64_t>(phaseBaseOffset);
    tiling.outputUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.outputQgScaledOffset = static_cast<int64_t>(qgScaledOffset);
    tiling.outputScratchOffset = static_cast<int64_t>(outputScratchOffset);

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    // Keep the workspace, raw gate and metadata alive until the current stream queues all stages.
    auto launch = [=, inputs = std::move(gateInputs)]() -> int {
        (void)inputs;
        if (beta.scalar_type() == at::kBFloat16) {
            if (safeGate) {
                LaunchStages<true, bfloat16_t, bfloat16_t>(
                    blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
            } else {
                LaunchStages<false, bfloat16_t, bfloat16_t>(
                    blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
            }
        } else if (q.scalar_type() == at::kBFloat16) {
            if (safeGate) {
                LaunchStages<true, bfloat16_t>(
                    blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
            } else {
                LaunchStages<false, bfloat16_t>(
                    blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
            }
        } else if (safeGate) {
            LaunchStages<true, half>(
                blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
        } else {
            LaunchStages<false, half>(
                blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("ChunkKdaFwdDirect", launch);
}

DirectReturn
ChunkKdaFwdDirectNpu(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, double scale, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate)
{
    const c10::OptionalDeviceGuard guard(q.device());
    CheckInputs(q, k, v, gk, beta, initialState, chunkSize);
    DirectOutputs outputs = MakeOutputs(q, v, chunkSize, outputFinalState);

    RunDirectStages(q, k, v, gk, beta, scale, chunkSize, initialState, outputFinalState, safeGate, outputs, {});

    c10::optional<at::Tensor> finalState = outputFinalState ?
        c10::optional<at::Tensor>(outputs.finalState) : c10::nullopt;
    return {outputs.attnOut, finalState, gk, outputs.aqk, outputs.akk, outputs.w, outputs.u,
            outputs.qg, outputs.kg, outputs.vNew, outputs.h, initialState};
}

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

Shape CheckRawInputs(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                 const at::Tensor &beta, c10::string_view layout, at::IntArrayRef cu, at::IntArrayRef indices,
                  int64_t chunkSize)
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
    TORCH_CHECK(chunkSize == CHUNK, "chunk_kda_fwd: chunk_size must be 64, got ", chunkSize);
    TORCH_CHECK(q.size(-1) == DIM && v.size(-1) == DIM, "chunk_kda_fwd: K and V must be 128");
    TORCH_CHECK(hk > 0 && hv > 0 && hv % hk == 0 && hv / hk <= MAX_GROUP,
                "chunk_kda_fwd: HV must be 1..16 times HK, got HV=", hv, ", HK=", hk);
    TORCH_CHECK(batch > 0 && tokens > 0 && tokens <= UINT32_MAX && hv <= UINT32_MAX / batch,
                "chunk_kda_fwd: invalid batch, token or head count for tiling, got ", v.sizes());
    const auto dtype = at::kBFloat16;
    auto valueShape = q.sizes().vec();
    valueShape[headAxis] = hv;
    CheckTensor(q, "q", q, q.sizes(), dtype);
    CheckTensor(k, "k", q, q.sizes(), dtype);
    CheckTensor(g, "g", q, valueShape, dtype, true);
    valueShape.back() = v.size(-1);
    CheckTensor(v, "v", q, valueShape, dtype);
    valueShape.pop_back();
    CheckTensor(beta, "beta", q, valueShape, dtype, true);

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

size_t BuildSchedule(Shape &shape, LaunchPlan &plan)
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
    p.inputSequenceMajor = shape.sequenceMajor;
    plan.arch22 = arch22;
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

std::vector<int64_t> OutputShape(const Shape &shape, std::initializer_list<int64_t> dims)
{
    std::vector<int64_t> sizes;
    if (!shape.packed) {
        sizes.push_back(shape.batch);
    }
    sizes.insert(sizes.end(), dims);
    return sizes;
}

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
    Shape shape = CheckRawInputs(q, k, v, g, beta, layout, cu.value_or(at::IntArrayRef{}),
                                 indices.value_or(at::IntArrayRef{}), chunkSize);
    const double epsilon = epsilonArg.value_or(DEFAULT_EPSILON);
    const bool useExp2 = exp2Arg.value_or(true);
    TORCH_CHECK(std::isfinite(static_cast<float>(epsilon)) && static_cast<float>(epsilon) > 0,
                "chunk_kda_fwd: epsilon must be positive and finite, got ", epsilon);
    TORCH_CHECK(!allowNeg || sigmoid,
                "chunk_kda_fwd: allow_neg_eigval requires use_beta_sigmoid_in_kernel");
    const bool switches = normalize || sigmoid || !useExp2 || epsilon != DEFAULT_EPSILON;
    const bool hasEmpty = std::find(shape.counts.begin(), shape.counts.end(), 0) != shape.counts.end();
    const bool single = hasEmpty || (!switches && shape.hv * shape.chunks < THREE_STAGE_MIN_WORK);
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
    // MakeOutputs and the original stages use BNSD dimensions. Sequence-major
    // storage is passed through to the kernel via inputSequenceMajor.
    const auto bnsd = [&](const at::Tensor &x) {
        auto batched = shape.packed ? x.unsqueeze(0) : x;
        return shape.sequenceMajor ? batched.transpose(1, 2) : batched;
    };
    auto outputs = MakeOutputs(bnsd(q), bnsd(v), CHUNK, storeFinal, shape.sequences, shape.chunks,
                               single || save || exportAux);
    auto &[out, final, aqk, akk, w, u, qg, kg, vNew, h] = outputs;
    auto gk = at::empty(w.sizes(), q.options().dtype(at::kFloat));

    if (!q.is_meta() && single) {
        DirectKdaTilingData tiling{};
        tiling.seqNum = shape.sequences;
        tiling.storeVNew = save;
        tiling.storeH = save || returnStates;
        tiling.isVarLen = !shape.counts.empty();
        tiling.inputSequenceMajor = shape.sequenceMajor && !shape.packed;
        tiling.inputRank = 4;
        tiling.gateDataType = g.scalar_type() == at::kFloat ? 2 : 1;
        tiling.lowerBound = lower;
        tiling.useGateInKernel = tiling.hasALog = useGate;
        tiling.hasDtBias = dtBias.has_value();
        const auto input = [&](const at::Tensor &x) {
            return tiling.inputSequenceMajor ? bnsd(x.contiguous()) : bnsd(x).contiguous();
        };
        auto raw = input(g);
        auto log = aLog ? aLog->contiguous() : at::Tensor{};
        auto bias = dtBias ? dtBias->contiguous() : at::Tensor{};
        tiling.rawGate = Ptr(raw);
        tiling.aLog = Ptr(log);
        tiling.dtBias = Ptr(bias);
        auto metadata = CopyMetadata(shape, q.device());
        tiling.cuSeqlens = Ptr(metadata);
        tiling.chunkIndices = tiling.isVarLen ? Ptr(metadata) + (shape.sequences + 1) * sizeof(int64_t) : nullptr;
        auto state = initial;
        if (state) {
            state = (stateVFirst ? initial->transpose(-1, -2) : *initial).contiguous();
        }
        RunDirectStages(input(q), input(k), input(v), gk, bnsd(beta).contiguous(), scale, chunkSize,
                        state, storeFinal, safeGate, outputs, tiling, {raw, log, bias, metadata});
        if (stateVFirst && storeFinal) {
            final = final.transpose(-1, -2).contiguous();
        }
        if (stateVFirst && (save || returnStates)) {
            h = h.transpose(-1, -2).contiguous();
        }
    } else if (!q.is_meta()) {
        LaunchPlan plan{};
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
        const auto bytes = BuildSchedule(shape, plan);
        // On A2 the no-state FwdH specialization can lose a chunk when neither
        // end of a chain has a state tensor. Complete the last update into scratch.
        // Finalize runs afterwards on the same stream and overwrites all of out.
        if (plan.arch22 && !initial && !storeFinal) {
            r.tiling.storeFinalState = true;
            const size_t stateBytes = shape.sequences * shape.hv * DIM * DIM * sizeof(float);
            final = out.nbytes() >= stateBytes ? out : at::empty(stateShape, q.options().dtype(at::kFloat));
        }
        auto workspace = at::empty({static_cast<int64_t>(bytes)}, q.options().dtype(at::kByte));
        auto metadata = CopyMetadata(shape, q.device());
        if (p.tiling.isVarLen) {
            p.cuSeqlens = r.cuSeqlens = plan.finalize.cuSeqlens = Ptr(metadata);
            p.chunkIndices = r.chunkIndices = plan.finalize.chunkIndices =
                Ptr(metadata) + (shape.sequences + 1) * sizeof(int64_t);
        }
        if (r.tiling.coreBoundCount) {
            r.tiling.coreBoundsGm = metadata.data_ptr<int64_t>() +
                (p.tiling.isVarLen ? shape.sequences + 1 + shape.chunks * 2 : 0);
        }
        const bool aux = exportAux || save;
        auto qgScaled = at::empty_like(w);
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
        const auto qIn = q.contiguous(), kIn = k.contiguous(), vIn = v.contiguous();
        const auto gIn = g.contiguous(), betaIn = beta.contiguous();
        const auto logIn = aLog ? aLog->contiguous() : at::Tensor{};
        const auto biasIn = dtBias ? dtBias->contiguous() : at::Tensor{};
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
        f.tiling.stateVFirst = stateVFirst;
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
        auto launch = [plan, stream, buffers = std::move(buffers)]() -> int {
            (void)buffers;
            LaunchThreeStages(plan, stream);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApi("ChunkKdaFwdDirect", launch);
    }
    if (shape.packed) {
        for (auto *tensor : {&out, &gk, &aqk, &akk, &w, &u, &qg, &kg, &vNew, &h}) {
            if (tensor->defined()) {
                *tensor = tensor->squeeze(0);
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
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirectMeta);
    m.impl("chunk_kda_fwd", ChunkKdaFwd);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirectNpu);
    m.impl("chunk_kda_fwd", ChunkKdaFwd);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
