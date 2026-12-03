// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnFlashKdaCpBwdGetWorkspaceSize(
    const aclTensor* commContext, const aclTensor* localCuSeqlens, const aclIntArray* preNumRanksByPart,
    const aclIntArray* postNumRanksByPart, const aclTensor* q, const aclTensor* k, const aclTensor* v,
    const aclTensor* gate, const aclTensor* beta, const aclTensor* aLog, const aclTensor* bias,
    const aclTensor* localSeqused, const aclTensor* initialState, const aclTensor* H0, const aclTensor* aqk,
    const aclTensor* akk, const aclTensor* gk, const aclTensor* w, const aclTensor* qg, const aclTensor* kg,
    const aclTensor* vNew, const aclTensor* h, const aclTensor* qRstd, const aclTensor* kRstd,
    const aclTensor* betaEff, const aclTensor* dOutput, const aclTensor* dFinalState,
    int64_t exchangeMode, int64_t epoch, const char* layout, double scale,
    bool useQkL2NormInKernel, bool useGateInKernel, bool useBetaSigmoidInKernel,
    bool allowNegEigval, double lowerBound, bool disableRecompute,
    aclTensor* dq, aclTensor* dk, aclTensor* dv, aclTensor* dg, aclTensor* dBeta, aclTensor* dALog,
    aclTensor* dBias, aclTensor* dInitialState, uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnFlashKdaCpBwd(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
