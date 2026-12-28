// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#endif
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclIntArray *cuSeqlensOptional, const aclTensor *initialStateOptional, double scale,
    int64_t layout,
    aclTensor *o, aclTensor *ht, uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

// V2 keeps V1's token-major views (packed: rank 3). With chunkSize=32, all switches false and ht present it
// implements V1, also accepting BF16 g/beta and BF16 initialState. ht may be nullptr to skip the final state;
// otherwise its dtype follows initialState, defaulting to FP32. chunkSize=32/64/128 partitions exports only.
// useExp2 must be false. useGate requires aLog and accepts optional dtBias; omit both otherwise.
// allowNegEigval requires useBetaSigmoid. stateVFirst selects V,K.
// Pass nullptr for every disabled output: disableRecompute enables gCumsum/a, additionally useQkL2norm enables
// qHat/kHat/qRstd/kRstd. betaEff and h follow useBetaSigmoid and returnIntermediateStates independently.
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnFwdV2GetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclIntArray *cu, const aclTensor *initialState, const aclTensor *aLog, const aclTensor *dtBias,
    double scale, int64_t layout, int64_t chunkSize, bool useExp2, bool useQkL2norm, bool useGate,
    bool useBetaSigmoid, bool allowNegEigval, bool disableRecompute, bool returnIntermediateStates, bool stateVFirst,
    aclTensor *o, aclTensor *ht, aclTensor *gCumsum, aclTensor *a, aclTensor *betaEff, aclTensor *h, aclTensor *qHat,
    aclTensor *kHat, aclTensor *qRstd, aclTensor *kRstd, uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnFwdV2(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
