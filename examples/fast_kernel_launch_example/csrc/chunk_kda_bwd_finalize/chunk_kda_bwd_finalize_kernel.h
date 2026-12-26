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
    Address q;
    Address k;
    Address v;
    Address gk;
    Address rawG;
    Address beta;
    Address aLog;
    Address dtBias;
    Address akk;
    Address vNew;
    Address h;
    Address dh;
    Address dvScan;
    Address dAqk;
    Address dqRaw;
    Address qRstd;
    Address kRstd;
    Address dq;
    Address dk;
    Address dv;
    Address dBeta;
    Address dG;
    Address dA;
    Address dBias;
    Address cu;
    Address indices;
    Address workspace;
};

union FinalizeTiling {
    KDA::ChunkKdaBwdFinalizeTilingData a5;
    KDA::Arch22::FinalizeTilingData a2;
};

template <class Gate, class DBeta>
void LaunchFinalize(FinalizeArgs args, const FinalizeTiling &tiling, uint32_t blocks, aclrtStream stream);
} // namespace ascend_ops::kda
