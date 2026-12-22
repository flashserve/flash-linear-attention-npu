/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#pragma once

#include "acl/acl.h"
#include "kernel_operator.h"
#include "fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/chunk_kda_bwd_finalize_struct.h"
#include "fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/arch22/chunk_kda_bwd_finalize_common.h"

namespace ascend_ops::kda {
struct FinalizeArgs {
    using Address = GM_ADDR;
    Address q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh, dvScan, dAqk, dqRaw, qRstd, kRstd;
    Address dq, dk, dv, dBeta, dG, dA, dBias;
    Address cu, indices, workspace;
};

union FinalizeTiling {
    KDA::ChunkKdaBwdFinalizeTilingData a5;
    KDA::Arch22::FinalizeTilingData a2;
};

template<class Gate, class DBeta>
void LaunchFinalize(FinalizeArgs args, const FinalizeTiling &tiling, uint32_t blocks, aclrtStream stream);
} // namespace ascend_ops::kda
