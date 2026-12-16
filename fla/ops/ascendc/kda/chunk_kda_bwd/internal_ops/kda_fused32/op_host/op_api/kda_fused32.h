// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <array>
#include "aclnn/aclnn_base.h"
#include "opdev/op_executor.h"
#include "../../../../op_kernel/arch22/fused32/contract.h"

namespace l0op {
struct KdaFused32Request {
    std::array<const aclTensor *, 24> inputs{};
    // dq, dk, dv, dg, db, dh0, dA, dbias
    std::array<const aclTensor *, 8> outputs{};
    KDA::Arch22::Fused32::Config config{};
    const aclIntArray *cu = nullptr, *chunkIndices = nullptr;
    const aclTensor *cuDevice = nullptr;
    const char *layout = nullptr;
};
aclnnStatus KdaFused32(KdaFused32Request &request, aclOpExecutor *executor);
}
