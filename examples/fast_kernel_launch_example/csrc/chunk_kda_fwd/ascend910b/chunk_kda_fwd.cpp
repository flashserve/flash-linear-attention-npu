/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#define KDA_DIRECT_ARCH22
#include "acl/acl.h"
#include "kernel_operator.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h"
#include "lib/matmul_intf.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vector.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h"

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

// A2 takes beta activation, exponent domain and output mode from runtime tiling.
template <typename G, typename Beta, uint32_t Norm, uint32_t Gate>
__global__ __aicore__ void KdaPrepareKernel(KdaPrepare::PrepareKernelArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(args.workspace);
    args.workspace = AscendC::GetUserWorkspace(args.workspace);
    KdaPrepare::Arch22::Run<Norm, Gate, G, Beta>(args);
}

template <typename G, typename Beta, uint32_t Norm>
void LaunchPrepare(const KdaPrepare::PrepareKernelArgs &args, aclrtStream stream)
{
    const auto blocks = args.tiling.usedCoreNum;
    switch (args.tiling.gateMode) {
        case CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS:
            KdaPrepareKernel<G, Beta, Norm, CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS><<<blocks, nullptr, stream>>>(args);
            break;
        case CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID:
            KdaPrepareKernel<G, Beta, Norm, CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID><<<blocks, nullptr, stream>>>(args);
            break;
        default:
            KdaPrepareKernel<G, Beta, Norm, CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP><<<blocks, nullptr, stream>>>(args);
    }
}

template <typename G, typename Beta>
void LaunchTypedPrepare(const KdaPrepare::PrepareKernelArgs &args, aclrtStream stream)
{
    if (args.tiling.normMode == CHUNK_KDA_FWD_PREPARE_NORM_L2) {
        return LaunchPrepare<G, Beta, CHUNK_KDA_FWD_PREPARE_NORM_L2>(args, stream);
    }
    LaunchPrepare<G, Beta, CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY>(args, stream);
}
} // namespace
} // namespace ascend_ops::ChunkKdaFwdDirect

#include "../chunk_kda_fwd_direct.cpp"
