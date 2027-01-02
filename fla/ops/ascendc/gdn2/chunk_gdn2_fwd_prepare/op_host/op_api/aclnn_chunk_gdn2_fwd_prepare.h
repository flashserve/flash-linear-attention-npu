/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once
#include "aclnn/aclnn_base.h"
extern "C" {
__attribute__((visibility("default"))) aclnnStatus aclnnChunkGdn2FwdPrepareGetWorkspaceSize(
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
    int64_t stopStage, uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default"))) aclnnStatus aclnnChunkGdn2FwdPrepare(void *workspace,uint64_t workspaceSize,aclOpExecutor *executor,aclrtStream stream);
}
