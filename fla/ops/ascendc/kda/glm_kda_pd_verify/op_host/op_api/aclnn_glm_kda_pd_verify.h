#pragma once
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaPdVerifyGetWorkspaceSize(
    const aclTensor *qkv, const aclTensor *rawG, const aclTensor *rawBeta, const aclTensor *outputGate,
    const aclTensor *convTaps, aclTensor *history, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *gamma, const aclTensor *checkpoint, const aclTensor *starts, const aclTensor *pages,
    const aclTensor *accepted, aclTensor *correction, aclTensor *keyGate, aclTensor *decayCache,
    aclTensor *normalizedKey, int64_t slots, int64_t historyPageStride, int64_t historyRowStride,
    int64_t statePageStride, int64_t stateHeadStride, double lowerBound, double normEps,
    aclTensor *gated, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnGlmKdaPdVerify(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
