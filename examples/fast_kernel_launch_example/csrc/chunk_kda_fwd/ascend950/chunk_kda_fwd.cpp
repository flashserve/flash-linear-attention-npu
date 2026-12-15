/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef KDA_PREPARE_KEY
#include "../chunk_kda_fwd_direct.cpp"
#else
// Prepare has twelve independent combinations of normalization, beta and
// exponent domain. Compile each specialization in parallel without Torch.
#include "acl/acl.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_struct.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_kernel.h"
#endif

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

template <uint32_t Norm, uint32_t Beta, bool Exp2>
struct Modes {
    static constexpr uint32_t norm = Norm;
    static constexpr uint32_t beta = Beta;
    static constexpr bool exp2 = Exp2;
};

// In save mode, only materialize the five optional backward tensors when requested.
template <typename M, uint32_t Gate, bool Save, bool Aux>
struct DirectPreparePolicy : KdaPrepare::PrepareCompilePolicy<
    static_cast<KdaPrepare::QkNormMode>(M::norm), static_cast<KdaPrepare::BetaMode>(M::beta),
    static_cast<KdaPrepare::GateMode>(Gate), M::exp2, Gate == CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID,
    Save ? KdaPrepare::OutputMode::Save : KdaPrepare::OutputMode::Forward> {
    static constexpr bool outputRecomputeAux = Aux;
};

template <typename M, typename GateT, typename BetaT, uint32_t Gate, bool Save, bool Aux>
__global__ __aicore__ void KdaPrepareKernel(KdaPrepare::PrepareKernelArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(args.workspace);
    args.workspace = AscendC::GetUserWorkspace(args.workspace);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    KdaPrepare::RunPrepare<GateT, BetaT, DirectPreparePolicy<M, Gate, Save, Aux>>(args);
#endif
}

template <typename M, typename GateT, typename BetaT, uint32_t Gate>
void LaunchGateMode(const KdaPrepare::PrepareKernelArgs &args, aclrtStream stream)
{
    const auto blocks = args.tiling.usedCoreNum;
    if (args.tiling.outputMode == CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE) {
        if (args.qHat != nullptr) {
            KdaPrepareKernel<M, GateT, BetaT, Gate, true, true><<<blocks, nullptr, stream>>>(args);
        } else {
            KdaPrepareKernel<M, GateT, BetaT, Gate, true, false><<<blocks, nullptr, stream>>>(args);
        }
        return;
    }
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
void LaunchPrepareVariant(const KdaPrepare::PrepareKernelArgs &args,
                          bool gateFp32, bool betaFp32, aclrtStream stream)
{
    using M = Modes<Norm, Beta, Exp2>;
    if (gateFp32) {
        if (betaFp32) {
            return LaunchTypedPrepare<M, float, float>(args, stream);
        }
        return LaunchTypedPrepare<M, float, bfloat16_t>(args, stream);
    }
    if (betaFp32) {
        return LaunchTypedPrepare<M, bfloat16_t, float>(args, stream);
    }
    return LaunchTypedPrepare<M, bfloat16_t, bfloat16_t>(args, stream);
}

template void LaunchPrepareVariant<KDA_PREPARE_KEY>(
    const KdaPrepare::PrepareKernelArgs &, bool, bool, aclrtStream);
} // namespace ascend_ops::ChunkKdaFwdDirect
#endif
