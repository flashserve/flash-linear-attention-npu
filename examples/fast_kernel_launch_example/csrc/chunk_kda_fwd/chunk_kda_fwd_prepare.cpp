/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#include "chunk_kda_fwd_launch.h"
#include "lib/matmul_intf.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_kernel.h"
#else
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vector.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h"
#endif

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

template <uint32_t Norm, uint32_t Beta, bool Exp2>
struct Modes {
    static constexpr uint32_t norm = Norm;
    static constexpr uint32_t beta = Beta;
    static constexpr bool exp2 = Exp2;
};

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// In save mode, only materialize the five optional backward tensors when requested.
template <typename M, uint32_t Gate, bool Save, bool Aux>
struct DirectPreparePolicy : KdaPrepare::PrepareCompilePolicy<
    static_cast<KdaPrepare::QkNormMode>(M::norm), static_cast<KdaPrepare::BetaMode>(M::beta),
    static_cast<KdaPrepare::GateMode>(Gate), M::exp2, Gate == CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID,
    Save ? KdaPrepare::OutputMode::Save : KdaPrepare::OutputMode::Forward> {
    static constexpr bool outputRecomputeAux = Aux;
};
#endif

template <typename M, typename GateT, typename BetaT, uint32_t Gate, bool Save, bool Aux>
__global__ __aicore__ void KdaPrepareKernel(KdaPrepare::PrepareKernelArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(args.workspace);
    args.workspace = AscendC::GetUserWorkspace(args.workspace);
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
    KdaPrepare::Arch22::Run<M::norm, Gate, GateT, BetaT>(args);
#else
    KdaPrepare::RunPrepare<GateT, BetaT, DirectPreparePolicy<M, Gate, Save, Aux>>(args);
#endif
}

template <typename M, typename GateT, typename BetaT, uint32_t Gate>
void LaunchGateMode(const KdaPrepare::PrepareKernelArgs &args, aclrtStream stream)
{
    const auto blocks = args.tiling.usedCoreNum;
#ifndef KDA_DIRECT_ARCH22
    // A2 selects saved outputs from runtime tiling. A5 specializes the stores.
    if (args.tiling.outputMode == CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE) {
        if (args.qHat != nullptr) {
            KdaPrepareKernel<M, GateT, BetaT, Gate, true, true><<<blocks, nullptr, stream>>>(args);
        } else {
            KdaPrepareKernel<M, GateT, BetaT, Gate, true, false><<<blocks, nullptr, stream>>>(args);
        }
        return;
    }
#endif
    KdaPrepareKernel<M, GateT, BetaT, Gate, false, false><<<blocks, nullptr, stream>>>(args);
}

template <typename M, typename GateT, typename BetaT>
void LaunchTypedPrepare(const KdaPrepare::PrepareKernelArgs &args, aclrtStream stream)
{
    switch (args.tiling.gateMode) {
        case CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS:
            return LaunchGateMode<M, GateT, BetaT, CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS>(args, stream);
        case CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID:
            return LaunchGateMode<M, GateT, BetaT, CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID>(args, stream);
        default:
            return LaunchGateMode<M, GateT, BetaT, CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP>(args, stream);
    }
}

} // namespace

template <uint32_t Norm, uint32_t Beta, bool Exp2>
void LaunchPrepareVariant(const LaunchPlan &plan, aclrtStream stream)
{
    using M = Modes<Norm, Beta, Exp2>;
    if (plan.gateFp32) {
        if (plan.betaFp32) {
            return LaunchTypedPrepare<M, float, float>(plan.prepare, stream);
        }
        return LaunchTypedPrepare<M, float, bfloat16_t>(plan.prepare, stream);
    }
    if (plan.betaFp32) {
        return LaunchTypedPrepare<M, bfloat16_t, float>(plan.prepare, stream);
    }
    return LaunchTypedPrepare<M, bfloat16_t, bfloat16_t>(plan.prepare, stream);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
