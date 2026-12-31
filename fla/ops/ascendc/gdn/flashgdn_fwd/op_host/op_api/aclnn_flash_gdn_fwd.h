// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#endif

// Q/K/V use token-major logical views (rank 3 for packed inputs). chunkSize must be 32.
// g, beta and initialState accept FP32 or BF16. Pass nullptr for ht to skip the final state;
// otherwise its dtype follows initialState, defaulting to FP32.
// useExp2 must be false. useGate requires aLog and accepts optional dtBias; omit both otherwise.
// allowNegEigval requires useBetaSigmoid. stateVFirst selects V,K.
// Pass nullptr for every disabled output: disableRecompute enables gCumsum/a, additionally useQkL2norm enables
// qHat/kHat/qRstd/kRstd. betaEff and h follow useBetaSigmoid and returnIntermediateStates independently.
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclIntArray *cu, const aclTensor *initialState, const aclTensor *aLog, const aclTensor *dtBias,
    double scale, int64_t layout, int64_t chunkSize, bool useExp2, bool useQkL2norm, bool useGate,
    bool useBetaSigmoid, bool allowNegEigval, bool disableRecompute, bool returnIntermediateStates, bool stateVFirst,
    aclTensor *o, aclTensor *ht, aclTensor *gCumsum, aclTensor *a, aclTensor *betaEff, aclTensor *h, aclTensor *qHat,
    aclTensor *kHat, aclTensor *qRstd, aclTensor *kRstd, uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
