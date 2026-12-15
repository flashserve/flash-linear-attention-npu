/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#pragma once

#include "acl/acl.h"
#include "kernel_operator.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_policy.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_struct.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_struct.h"

namespace ascend_ops::ChunkKdaFwdDirect {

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

template <uint32_t Norm, uint32_t Beta, bool Exp2>
void LaunchPrepareVariant(const LaunchPlan &plan, aclrtStream stream);

void LaunchPrepare(const LaunchPlan &plan, aclrtStream stream);
void LaunchRecurrent(const LaunchPlan &plan, aclrtStream stream);
void LaunchFinalize(const LaunchPlan &plan, aclrtStream stream);

} // namespace ascend_ops::ChunkKdaFwdDirect
