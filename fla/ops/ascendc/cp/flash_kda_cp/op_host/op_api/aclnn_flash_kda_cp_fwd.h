// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnFlashKdaCpFwdGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* gate,
    const aclTensor* beta, const aclTensor* aLog, const aclTensor* bias, const aclTensor* localCuSeqlens,
    const aclIntArray* preNumRanksByPart, const aclIntArray* postNumRanksByPart, const aclTensor* commContext,
    const aclTensor* initialState, int64_t globalSeqStart,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode, int64_t epoch,
    const char* layout, double scale, double lowerBound, bool stateVFirst,
    bool safeGate, bool useGateInKernel, bool useQkL2NormInKernel, bool useBetaSigmoidInKernel,
    bool disableRecompute,
    aclTensor* out, aclTensor* finalState, aclTensor* H0, aclTensor* aqk, aclTensor* akk,
    aclTensor* gk, aclTensor* w, aclTensor* qg, aclTensor* kg, aclTensor* vNew, aclTensor* h,
    aclTensor* qHat, aclTensor* kHat, aclTensor* qRstd, aclTensor* kRstd, aclTensor* betaEff,
    uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnFlashKdaCpFwd(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
