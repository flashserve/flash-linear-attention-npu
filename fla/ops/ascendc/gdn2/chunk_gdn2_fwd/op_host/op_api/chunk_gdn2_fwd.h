/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once
#include <array>
#include "opdev/op_executor.h"
namespace l0op {
using ChunkGdn2FwdOutputs=std::array<const aclTensor *,12>;
ChunkGdn2FwdOutputs ChunkGdn2Fwd(
    const aclTensor * q,
    const aclTensor * k,
    const aclTensor * v,
    const aclTensor * g,
    const aclTensor * bGate,
    const aclTensor * wGate,
    const aclTensor * aLogOptional,
    const aclTensor * dtBiasOptional,
    const aclIntArray * cuSeqlensOptional,
    const aclIntArray * chunkIndicesOptional,
    const aclTensor * initialState,
    const char * layout,
    double scale,
    int64_t chunkSize,
    double epsilon,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool safeGate,
    double lowerBound,
    bool useExp2,
    const aclTensor * gkOut,
    const aclTensor * aqkOut,
    const aclTensor * akkOut,
    const aclTensor * wOut,
    const aclTensor * uOut,
    const aclTensor * qgOut,
    const aclTensor * kgOut,
    const aclTensor * qgScaledOut,
    const aclTensor * qHatOut,
    const aclTensor * kHatOut,
    const aclTensor * qRstdOut,
    const aclTensor * kRstdOut,
    const aclTensor * attnOut, const aclTensor * finalState,
    const aclTensor * vNew, const aclTensor * h, int64_t stopStage, aclOpExecutor *executor, bool useBoundedGate = false, bool stateVFirst = false);
}
