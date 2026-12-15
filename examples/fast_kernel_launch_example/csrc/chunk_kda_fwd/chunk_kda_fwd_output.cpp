/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#include "chunk_kda_fwd_launch.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

template <bool StoreFinal, bool DenseT16, bool StateVFirst, bool Exp2>
__global__ __aicore__ void KdaRecurrentKernel(GDN::FwdHKernelArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(args.workspace);
    args.workspace = AscendC::GetUserWorkspace(args.workspace);
    using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::KEY_GK, Exp2, true, StoreFinal, DenseT16>;
    GDN::RunFwdHTyped<float, Policy, StateVFirst>(args);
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

} // namespace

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

} // namespace ascend_ops::ChunkKdaFwdDirect
